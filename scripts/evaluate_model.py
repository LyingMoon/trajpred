"""Comprehensive model evaluation script for trajectory prediction models."""

import argparse
import logging
from pathlib import Path
from typing import Optional, List

import torch
import numpy as np
from torch_geometric.loader import DataLoader
from torch.utils.data import DataLoader as StandardDataLoader

from trajpred_project.config import BaseConfig, DataConfig, ModelConfig
from trajpred_project.vector_transformer.utils.dataset import GraphDataset
from trajpred_project.vector_transformer.vectornet.vectornet import VectornetGNN
from trajpred_project.vector_transformer.vectornet.transformer_net import TransformerModel
from trajpred_project.evaluation import ModelEvaluator, TrajectoryMetrics
from trajpred_project.utils import setup_logger, get_device, load_checkpoint

logger = logging.getLogger(__name__)


def create_model(model_type: str, model_config: ModelConfig, data_config: DataConfig):
    """Create model based on type."""
    out_channels = data_config.num_future_poses * 2

    if model_type == "vectornet":
        config = model_config.vectornet
        return VectornetGNN(
            in_channels=config.in_channels,
            out_channels=out_channels,
            num_subgraph_layers=config.num_subgraph_layers,
            num_global_graph_layer=config.num_global_graph_layer,
            subgraph_width=config.subgraph_width,
            global_graph_width=config.global_graph_width,
            traj_pred_mlp_width=config.traj_pred_mlp_width
        )
    elif model_type == "transformer":
        config = model_config.transformer
        return TransformerModel(
            in_channels=config.in_channels,
            out_channels=out_channels,
            num_layers=config.num_layers,
            hidden_dim=config.hidden_dim,
            num_heads=config.num_heads,
            traj_pred_mlp_width=config.traj_pred_mlp_width
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def create_data_loader(data_config: DataConfig, base_config: BaseConfig, model_type: str):
    """Create appropriate data loader based on model type."""
    dataset = GraphDataset(base_config.save_path)

    if model_type == "vectornet":
        return DataLoader(dataset, batch_size=1, shuffle=False)
    elif model_type == "transformer":
        def collate_fn(batch):
            x_list = []
            y_list = []
            batch_sizes = []

            for data in batch:
                x_list.append(data.x)
                y = data.y.view(-1, data_config.num_future_poses * 2)
                y_list.append(y[0])
                batch_sizes.append(data.x.size(0))

            y = torch.stack(y_list)
            x = torch.cat(x_list, dim=0)

            return {
                'x': x,
                'y': y,
                'batch_sizes': batch_sizes
            }

        return StandardDataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def evaluate_single_model(
    checkpoint_path: Path,
    model_type: str,
    output_dir: Path,
    evaluate_robustness: bool = True,
    save_predictions: bool = False
) -> None:
    """
    Evaluate a single model.

    Args:
        checkpoint_path: Path to model checkpoint
        model_type: Type of model ("vectornet" or "transformer")
        output_dir: Directory to save results
        evaluate_robustness: Whether to evaluate robustness to noise
        save_predictions: Whether to save model predictions
    """
    # Initialize configurations
    base_config = BaseConfig()
    data_config = DataConfig()
    model_config = ModelConfig(model_type=model_type)

    # Setup logging
    log_dir = output_dir / "logs"
    logger = setup_logger(
        name="model_evaluation",
        log_file=log_dir / f"evaluation_{model_type}.log"
    )

    logger.info(f"Starting evaluation of {model_type} model")
    logger.info(f"Checkpoint: {checkpoint_path}")

    # Create model
    model = create_model(model_type, model_config, data_config)
    device = get_device(base_config.device)

    # Load checkpoint
    try:
        load_checkpoint(checkpoint_path, model, device=device)
        logger.info("Model checkpoint loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load checkpoint: {e}")
        return

    # Create data loader
    data_loader = create_data_loader(data_config, base_config, model_type)
    logger.info(f"Created data loader with {len(data_loader)} batches")

    # Create evaluator
    evaluator = ModelEvaluator(model, device)

    # Standard evaluation
    logger.info("Starting standard evaluation...")
    standard_results = evaluator.evaluate_dataset(
        data_loader,
        save_predictions=save_predictions,
        output_dir=output_dir / "standard"
    )

    # Robustness evaluation
    if evaluate_robustness:
        logger.info("Starting robustness evaluation...")
        robustness_results = evaluator.evaluate_robustness(
            data_loader,
            noise_types=["gaussian", "blur", "occlusion"],
            output_dir=output_dir / "robustness"
        )

    logger.info("Evaluation completed successfully!")


def evaluate_multiple_models(
    checkpoint_dir: Path,
    output_dir: Path,
    model_patterns: Optional[List[str]] = None
) -> None:
    """
    Evaluate multiple models and compare them.

    Args:
        checkpoint_dir: Directory containing model checkpoints
        output_dir: Directory to save results
        model_patterns: Patterns to match checkpoint files
    """
    if model_patterns is None:
        model_patterns = ["*.pth", "*.pt", "*.ckpt"]

    # Find all checkpoint files
    checkpoint_files = []
    for pattern in model_patterns:
        checkpoint_files.extend(checkpoint_dir.glob(pattern))

    if not checkpoint_files:
        logger.error(f"No checkpoint files found in {checkpoint_dir}")
        return

    logger.info(f"Found {len(checkpoint_files)} checkpoint files")

    # Initialize configurations
    base_config = BaseConfig()
    data_config = DataConfig()

    # Create data loader (assume VectorNet format for comparison)
    data_loader = create_data_loader(data_config, base_config, "vectornet")

    # Create evaluator with dummy model (will be replaced for each evaluation)
    model_config = ModelConfig(model_type="vectornet")
    dummy_model = create_model("vectornet", model_config, data_config)
    evaluator = ModelEvaluator(dummy_model)

    # Prepare model paths dictionary
    model_paths = {path.stem: path for path in checkpoint_files}

    # Compare models
    logger.info("Starting model comparison...")
    comparison_results = evaluator.compare_models(
        model_paths,
        data_loader,
        output_dir / "comparison"
    )

    # Log comparison summary
    logger.info("\n" + "="*50)
    logger.info("MODEL COMPARISON SUMMARY")
    logger.info("="*50)

    for model_name, metrics in comparison_results.items():
        if "error" in metrics:
            logger.error(f"{model_name}: {metrics['error']}")
        else:
            ade = metrics.get('ADE', 'N/A')
            fde = metrics.get('FDE', 'N/A')
            logger.info(f"{model_name}: ADE={ade:.4f}, FDE={fde:.4f}")


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Evaluate trajectory prediction models")

    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Path to model checkpoint file"
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        help="Directory containing multiple checkpoints to compare"
    )
    parser.add_argument(
        "--model-type",
        choices=["vectornet", "transformer"],
        default="vectornet",
        help="Type of model to evaluate"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evaluation_results"),
        help="Directory to save evaluation results"
    )
    parser.add_argument(
        "--no-robustness",
        action="store_true",
        help="Skip robustness evaluation"
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Save model predictions"
    )

    args = parser.parse_args()

    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Setup logging
    logger = setup_logger(
        "evaluation_main",
        log_file=args.output_dir / "evaluation.log"
    )

    try:
        if args.checkpoint:
            # Evaluate single model
            evaluate_single_model(
                checkpoint_path=args.checkpoint,
                model_type=args.model_type,
                output_dir=args.output_dir,
                evaluate_robustness=not args.no_robustness,
                save_predictions=args.save_predictions
            )
        elif args.checkpoint_dir:
            # Evaluate multiple models
            evaluate_multiple_models(
                checkpoint_dir=args.checkpoint_dir,
                output_dir=args.output_dir
            )
        else:
            logger.error("Must specify either --checkpoint or --checkpoint-dir")
            return

    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        raise


if __name__ == "__main__":
    main()