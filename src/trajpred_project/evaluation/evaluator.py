"""Model evaluator for trajectory prediction models."""

import time
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List
import json

import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

from .metrics import TrajectoryMetrics, evaluate_noise_robustness
from ..utils import get_device, load_checkpoint

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Comprehensive model evaluator for trajectory prediction."""

    def __init__(
        self,
        model: torch.nn.Module,
        device: Optional[torch.device] = None,
        metrics: Optional[TrajectoryMetrics] = None
    ):
        """
        Initialize evaluator.

        Args:
            model: PyTorch model to evaluate
            device: Device to run evaluation on
            metrics: Metrics to compute
        """
        self.model = model
        self.device = device or get_device()
        self.metrics = metrics or TrajectoryMetrics()
        self.model.to(self.device)

    def evaluate_dataset(
        self,
        data_loader: DataLoader,
        save_predictions: bool = False,
        output_dir: Optional[Path] = None
    ) -> Dict[str, Any]:
        """
        Evaluate model on a dataset.

        Args:
            data_loader: Data loader for evaluation
            save_predictions: Whether to save predictions
            output_dir: Directory to save results

        Returns:
            Dictionary with evaluation results
        """
        logger.info(f"Starting evaluation on {len(data_loader)} batches")

        self.model.eval()
        all_predictions = []
        all_targets = []
        batch_metrics = []

        start_time = time.time()

        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(data_loader, desc="Evaluating")):
                try:
                    # Move batch to device
                    batch = self._move_batch_to_device(batch)

                    # Get predictions
                    predictions = self.model(batch)

                    # Get targets
                    if hasattr(batch, 'y'):
                        targets = batch.y.view(-1, predictions.shape[-1])
                    elif isinstance(batch, dict) and 'y' in batch:
                        targets = batch['y']
                    else:
                        logger.warning(f"Cannot extract targets from batch {batch_idx}")
                        continue

                    # Convert to CPU
                    pred_cpu = predictions.cpu()
                    targ_cpu = targets.cpu()

                    # Store for overall metrics
                    all_predictions.append(pred_cpu)
                    all_targets.append(targ_cpu)

                    # Compute batch metrics
                    batch_result = self.metrics(pred_cpu, targ_cpu)
                    batch_metrics.append(batch_result)

                except Exception as e:
                    logger.error(f"Error in batch {batch_idx}: {e}")
                    continue

        evaluation_time = time.time() - start_time

        if not all_predictions:
            logger.error("No valid predictions found!")
            return {"error": "No valid predictions"}

        # Concatenate all predictions and targets
        all_pred = torch.cat(all_predictions, dim=0)
        all_targ = torch.cat(all_targets, dim=0)

        # Compute overall metrics
        overall_metrics = self.metrics(all_pred, all_targ)

        # Compute per-batch statistics
        metric_names = list(batch_metrics[0].keys()) if batch_metrics else []
        per_batch_stats = {}

        for metric_name in metric_names:
            values = [batch_result[metric_name] for batch_result in batch_metrics
                     if metric_name in batch_result and not np.isnan(batch_result[metric_name])]
            if values:
                per_batch_stats[f"{metric_name}_std"] = np.std(values)
                per_batch_stats[f"{metric_name}_min"] = np.min(values)
                per_batch_stats[f"{metric_name}_max"] = np.max(values)

        results = {
            "overall_metrics": overall_metrics,
            "per_batch_stats": per_batch_stats,
            "num_samples": len(all_pred),
            "num_batches": len(batch_metrics),
            "evaluation_time": evaluation_time,
            "samples_per_second": len(all_pred) / evaluation_time
        }

        # Save predictions if requested
        if save_predictions and output_dir:
            self._save_predictions(all_pred, all_targ, output_dir)

        # Save results
        if output_dir:
            self._save_results(results, output_dir)

        logger.info(f"Evaluation completed in {evaluation_time:.2f}s")
        logger.info(f"Overall ADE: {overall_metrics.get('ADE', 'N/A'):.4f}")
        logger.info(f"Overall FDE: {overall_metrics.get('FDE', 'N/A'):.4f}")

        return results

    def evaluate_robustness(
        self,
        data_loader: DataLoader,
        noise_types: List[str] = ["gaussian", "blur", "occlusion"],
        output_dir: Optional[Path] = None
    ) -> Dict[str, Dict[str, float]]:
        """
        Evaluate model robustness to noise.

        Args:
            data_loader: Data loader for evaluation
            noise_types: Types of noise to evaluate
            output_dir: Directory to save results

        Returns:
            Dictionary of noise type -> metrics
        """
        logger.info("Starting robustness evaluation")

        results = evaluate_noise_robustness(
            self.model, data_loader, self.device, noise_types
        )

        # Add clean baseline
        logger.info("Evaluating on clean data")
        clean_results = self.evaluate_dataset(data_loader, save_predictions=False)
        results["clean"] = clean_results["overall_metrics"]

        if output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)
            with open(output_dir / "robustness_results.json", "w") as f:
                json.dump(results, f, indent=2)

        # Log results
        for noise_type, metrics in results.items():
            logger.info(f"{noise_type.capitalize()} - ADE: {metrics.get('ADE', 'N/A'):.4f}, "
                       f"FDE: {metrics.get('FDE', 'N/A'):.4f}")

        return results

    def compare_models(
        self,
        model_paths: Dict[str, Path],
        data_loader: DataLoader,
        output_dir: Optional[Path] = None
    ) -> Dict[str, Dict[str, float]]:
        """
        Compare multiple trained models.

        Args:
            model_paths: Dictionary of model_name -> checkpoint_path
            data_loader: Data loader for evaluation
            output_dir: Directory to save results

        Returns:
            Dictionary of model_name -> metrics
        """
        results = {}

        for model_name, checkpoint_path in model_paths.items():
            logger.info(f"Evaluating model: {model_name}")

            try:
                # Load checkpoint
                load_checkpoint(checkpoint_path, self.model, device=self.device)

                # Evaluate
                model_results = self.evaluate_dataset(data_loader, save_predictions=False)
                results[model_name] = model_results["overall_metrics"]

            except Exception as e:
                logger.error(f"Failed to evaluate {model_name}: {e}")
                results[model_name] = {"error": str(e)}

        if output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)
            with open(output_dir / "model_comparison.json", "w") as f:
                json.dump(results, f, indent=2)

        return results

    def _move_batch_to_device(self, batch):
        """Move batch data to device."""
        if hasattr(batch, 'to'):
            return batch.to(self.device)
        elif isinstance(batch, dict):
            return {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                   for k, v in batch.items()}
        else:
            return batch

    def _save_predictions(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        output_dir: Path
    ):
        """Save predictions and targets."""
        output_dir.mkdir(parents=True, exist_ok=True)

        np.save(output_dir / "predictions.npy", predictions.numpy())
        np.save(output_dir / "targets.npy", targets.numpy())

        logger.info(f"Predictions saved to {output_dir}")

    def _save_results(self, results: Dict[str, Any], output_dir: Path):
        """Save evaluation results."""
        output_dir.mkdir(parents=True, exist_ok=True)

        with open(output_dir / "evaluation_results.json", "w") as f:
            # Convert any numpy types to Python types for JSON serialization
            serializable_results = self._make_serializable(results)
            json.dump(serializable_results, f, indent=2)

        logger.info(f"Results saved to {output_dir}")

    def _make_serializable(self, obj):
        """Convert numpy types to Python types for JSON serialization."""
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        else:
            return obj