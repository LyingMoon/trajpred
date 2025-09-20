"""Refactored VectorNet training script with professional structure."""

import argparse
import logging
from pathlib import Path
from typing import Optional

import torch
import numpy as np
from torch_geometric.loader import DataLoader

from trajpred_project.config import BaseConfig, DataConfig, ModelConfig, TrainingConfig
from trajpred_project.vector_transformer.utils.dataset import GraphDataset
from trajpred_project.vector_transformer.vectornet.vectornet import VectornetGNN
from trajpred_project.training.trainer import TrajectoryTrainer
from trajpred_project.utils import setup_logger, get_device

logger = logging.getLogger(__name__)


class VectorNetTrainer(TrajectoryTrainer):
    """Specialized trainer for VectorNet models."""

    def _compute_loss(self, batch) -> torch.Tensor:
        """Compute loss for VectorNet model."""
        predictions = self.model(batch)
        targets = batch.y.view(-1, predictions.shape[-1]).float()
        return torch.nn.functional.mse_loss(predictions, targets)


def create_data_loaders(
    data_config: DataConfig,
    base_config: BaseConfig,
    training_config: TrainingConfig
) -> tuple[DataLoader, DataLoader]:
    """
    Create training and validation data loaders.

    Args:
        data_config: Data configuration
        base_config: Base configuration with paths
        training_config: Training configuration

    Returns:
        Tuple of (train_loader, val_loader)
    """
    # Load datasets
    train_dataset = GraphDataset(base_config.save_path).shuffle()
    val_dataset = GraphDataset(base_config.save_path)

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=training_config.batch_size,
        shuffle=training_config.shuffle,
        num_workers=training_config.num_workers,
        pin_memory=training_config.pin_memory
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=training_config.batch_size,
        shuffle=False,
        num_workers=training_config.num_workers,
        pin_memory=training_config.pin_memory
    )

    return train_loader, val_loader


def create_model(
    model_config: ModelConfig,
    data_config: DataConfig
) -> VectornetGNN:
    """
    Create VectorNet model.

    Args:
        model_config: Model configuration
        data_config: Data configuration

    Returns:
        VectorNet model instance
    """
    vectornet_config = model_config.vectornet
    out_channels = data_config.num_future_poses * 2  # x, y coordinates

    model = VectornetGNN(
        in_channels=vectornet_config.in_channels,
        out_channels=out_channels,
        num_subgraph_layers=vectornet_config.num_subgraph_layers,
        num_global_graph_layer=vectornet_config.num_global_graph_layer,
        subgraph_width=vectornet_config.subgraph_width,
        global_graph_width=vectornet_config.global_graph_width,
        traj_pred_mlp_width=vectornet_config.traj_pred_mlp_width
    )

    return model


def main(
    config_path: Optional[Path] = None,
    resume_from: Optional[Path] = None
) -> None:
    """
    Main training function.

    Args:
        config_path: Path to configuration file (if using external config)
        resume_from: Path to checkpoint to resume from
    """
    # Initialize configurations
    base_config = BaseConfig()
    data_config = DataConfig()
    model_config = ModelConfig(model_type="vectornet")
    training_config = TrainingConfig()

    # Setup logging
    logger = setup_logger("vectornet_training")
    logger.info("Starting VectorNet training")

    # Set random seeds for reproducibility
    torch.manual_seed(base_config.seed)
    np.random.seed(base_config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(base_config.seed)

    try:
        # Create data loaders
        logger.info("Creating data loaders...")
        train_loader, val_loader = create_data_loaders(
            data_config, base_config, training_config
        )
        logger.info(f"Train samples: {len(train_loader.dataset)}, "
                   f"Val samples: {len(val_loader.dataset)}")

        # Create model
        logger.info("Creating VectorNet model...")
        model = create_model(model_config, data_config)
        logger.info(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")

        # Create trainer
        trainer = VectorNetTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=training_config,
            base_config=base_config,
            model_name="vectornet"
        )

        # Start training
        logger.info("Starting training...")
        results = trainer.train(resume_from=resume_from)

        logger.info("Training completed successfully!")
        logger.info(f"Best validation loss: {results['best_val_loss']:.4f}")
        logger.info(f"Total epochs: {results['total_epochs']}")
        logger.info(f"Total time: {results['total_time']:.2f}s")

    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train VectorNet model")
    parser.add_argument(
        "--config",
        type=Path,
        help="Path to configuration file"
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="Path to checkpoint to resume from"
    )

    args = parser.parse_args()
    main(config_path=args.config, resume_from=args.resume)