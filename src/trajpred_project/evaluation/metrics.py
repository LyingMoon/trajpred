"""Trajectory prediction evaluation metrics."""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class ADE:
    """Average Displacement Error metric."""

    def __init__(self):
        self.name = "ADE"

    def __call__(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> float:
        """
        Calculate Average Displacement Error.

        Args:
            predictions: Predicted trajectories [batch_size, time_steps, 2]
            targets: Ground truth trajectories [batch_size, time_steps, 2]
            mask: Optional mask for valid time steps [batch_size, time_steps]

        Returns:
            ADE value
        """
        # Reshape if needed
        if predictions.dim() == 2:
            predictions = predictions.view(predictions.shape[0], -1, 2)
        if targets.dim() == 2:
            targets = targets.view(targets.shape[0], -1, 2)

        # Calculate L2 distance at each time step
        displacement = torch.norm(predictions - targets, dim=-1)  # [batch_size, time_steps]

        if mask is not None:
            displacement = displacement * mask
            valid_steps = mask.sum()
            if valid_steps == 0:
                return 0.0
            return (displacement.sum() / valid_steps).item()
        else:
            return displacement.mean().item()


class FDE:
    """Final Displacement Error metric."""

    def __init__(self):
        self.name = "FDE"

    def __call__(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> float:
        """
        Calculate Final Displacement Error.

        Args:
            predictions: Predicted trajectories [batch_size, time_steps, 2]
            targets: Ground truth trajectories [batch_size, time_steps, 2]
            mask: Optional mask for valid time steps [batch_size, time_steps]

        Returns:
            FDE value
        """
        # Reshape if needed
        if predictions.dim() == 2:
            predictions = predictions.view(predictions.shape[0], -1, 2)
        if targets.dim() == 2:
            targets = targets.view(targets.shape[0], -1, 2)

        # Get final time step for each sequence
        if mask is not None:
            # Find last valid time step for each sequence
            last_valid_indices = mask.sum(dim=1) - 1  # [batch_size]
            batch_indices = torch.arange(predictions.shape[0])
            final_predictions = predictions[batch_indices, last_valid_indices]
            final_targets = targets[batch_indices, last_valid_indices]
        else:
            # Use last time step
            final_predictions = predictions[:, -1]  # [batch_size, 2]
            final_targets = targets[:, -1]  # [batch_size, 2]

        # Calculate L2 distance
        final_displacement = torch.norm(final_predictions - final_targets, dim=-1)
        return final_displacement.mean().item()


class TrajectoryMetrics:
    """Container for multiple trajectory prediction metrics."""

    def __init__(self, metrics: Optional[List] = None):
        """
        Initialize trajectory metrics.

        Args:
            metrics: List of metric instances. Defaults to [ADE(), FDE()]
        """
        if metrics is None:
            self.metrics = [ADE(), FDE()]
        else:
            self.metrics = metrics

    def __call__(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Dict[str, float]:
        """
        Calculate all metrics.

        Args:
            predictions: Predicted trajectories
            targets: Ground truth trajectories
            mask: Optional mask for valid time steps

        Returns:
            Dictionary of metric names and values
        """
        results = {}
        for metric in self.metrics:
            try:
                value = metric(predictions, targets, mask)
                results[metric.name] = value
            except Exception as e:
                logger.warning(f"Failed to compute {metric.name}: {e}")
                results[metric.name] = float('inf')

        return results


def compute_displacement_errors(
    predictions: np.ndarray,
    targets: np.ndarray
) -> Tuple[float, float]:
    """
    Compute ADE and FDE from numpy arrays.

    Args:
        predictions: Predicted trajectories [batch_size, time_steps, 2]
        targets: Ground truth trajectories [batch_size, time_steps, 2]

    Returns:
        Tuple of (ADE, FDE)
    """
    # Convert to torch tensors
    pred_tensor = torch.from_numpy(predictions).float()
    target_tensor = torch.from_numpy(targets).float()

    # Calculate metrics
    ade_metric = ADE()
    fde_metric = FDE()

    ade = ade_metric(pred_tensor, target_tensor)
    fde = fde_metric(pred_tensor, target_tensor)

    return ade, fde


def evaluate_noise_robustness(
    model: torch.nn.Module,
    data_loader,
    device: torch.device,
    noise_types: List[str] = ["gaussian", "blur", "occlusion"]
) -> Dict[str, Dict[str, float]]:
    """
    Evaluate model robustness to different noise types.

    Args:
        model: Trained model
        data_loader: Data loader with clean data
        device: Device to run evaluation on
        noise_types: Types of noise to evaluate

    Returns:
        Dictionary of noise type -> metrics
    """
    model.eval()
    results = {}

    with torch.no_grad():
        for noise_type in noise_types:
            logger.info(f"Evaluating robustness to {noise_type} noise")

            all_predictions = []
            all_targets = []

            for batch in data_loader:
                batch = batch.to(device)

                # Apply noise based on type
                if noise_type == "gaussian":
                    # Add Gaussian noise to input features
                    if hasattr(batch, 'x'):
                        batch.x += torch.randn_like(batch.x) * 0.1
                elif noise_type == "blur":
                    # Simulate motion blur (simplified)
                    if hasattr(batch, 'x'):
                        batch.x = torch.nn.functional.avg_pool1d(
                            batch.x.unsqueeze(0), kernel_size=3, stride=1, padding=1
                        ).squeeze(0)
                elif noise_type == "occlusion":
                    # Random occlusion
                    if hasattr(batch, 'x'):
                        mask = torch.rand_like(batch.x) > 0.1  # 10% occlusion
                        batch.x = batch.x * mask

                # Get predictions
                predictions = model(batch)
                targets = batch.y.view(-1, predictions.shape[-1])

                all_predictions.append(predictions.cpu())
                all_targets.append(targets.cpu())

            # Compute metrics
            all_pred = torch.cat(all_predictions, dim=0)
            all_targ = torch.cat(all_targets, dim=0)

            metrics = TrajectoryMetrics()
            results[noise_type] = metrics(all_pred, all_targ)

    return results