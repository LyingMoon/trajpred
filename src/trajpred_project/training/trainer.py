"""Professional training framework for trajectory prediction models."""

import time
import logging
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..config import BaseConfig, TrainingConfig
from ..utils import setup_logger, get_device, save_checkpoint, load_checkpoint

logger = logging.getLogger(__name__)


class TrajectoryTrainer:
    """Professional trainer class for trajectory prediction models."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainingConfig,
        base_config: BaseConfig,
        model_name: str = "model"
    ):
        """
        Initialize the trainer.

        Args:
            model: PyTorch model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            config: Training configuration
            base_config: Base configuration with paths
            model_name: Name for saving checkpoints
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.base_config = base_config
        self.model_name = model_name

        # Setup device
        self.device = get_device(base_config.device)
        self.model.to(self.device)

        # Setup optimizer and scheduler
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )

        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=config.decay_lr_every,
            gamma=config.decay_lr_factor
        )

        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.patience_counter = 0

        # Setup logging
        log_dir = Path(base_config.save_path) / "logs"
        self.logger = setup_logger(
            name=f"trainer_{model_name}",
            log_file=log_dir / f"training_{model_name}.log"
        )

    def train_epoch(self) -> Dict[str, float]:
        """
        Train for one epoch.

        Returns:
            Dictionary with training metrics
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        progress_bar = tqdm(
            self.train_loader,
            desc=f"Epoch {self.current_epoch + 1}/{self.config.epochs}",
            leave=False
        )

        for batch_idx, batch in enumerate(progress_bar):
            try:
                # Move batch to device
                batch = self._move_batch_to_device(batch)

                # Forward pass
                self.optimizer.zero_grad()
                loss = self._compute_loss(batch)

                # Backward pass
                loss.backward()

                # Gradient clipping
                if self.config.gradient_clip_val is not None:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.gradient_clip_val
                    )

                self.optimizer.step()

                # Update metrics
                total_loss += loss.item()
                num_batches += 1

                # Update progress bar
                progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})

                # Log periodically
                if (batch_idx + 1) % self.config.show_every == 0:
                    self.logger.info(
                        f"Epoch {self.current_epoch + 1}, Batch {batch_idx + 1}: "
                        f"Loss = {loss.item():.4f}, LR = {self.optimizer.param_groups[0]['lr']:.6f}"
                    )

            except Exception as e:
                self.logger.error(f"Error in training batch {batch_idx}: {e}")
                raise

        avg_loss = total_loss / max(num_batches, 1)
        return {"train_loss": avg_loss}

    def validate(self) -> Dict[str, float]:
        """
        Validate the model.

        Returns:
            Dictionary with validation metrics
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validating", leave=False):
                try:
                    batch = self._move_batch_to_device(batch)
                    loss = self._compute_loss(batch)
                    total_loss += loss.item()
                    num_batches += 1
                except Exception as e:
                    self.logger.error(f"Error in validation batch: {e}")
                    continue

        avg_loss = total_loss / max(num_batches, 1)
        return {"val_loss": avg_loss}

    def train(self, resume_from: Optional[Path] = None) -> Dict[str, Any]:
        """
        Full training loop.

        Args:
            resume_from: Path to checkpoint to resume from

        Returns:
            Training history and final metrics
        """
        # Resume from checkpoint if provided
        if resume_from:
            checkpoint_info = load_checkpoint(
                resume_from, self.model, self.optimizer, self.scheduler, self.device
            )
            self.current_epoch = checkpoint_info["epoch"]
            self.best_val_loss = checkpoint_info["loss"]
            self.logger.info(f"Resumed training from epoch {self.current_epoch}")

        training_history = {"train_loss": [], "val_loss": []}

        self.logger.info(f"Starting training for {self.config.epochs} epochs")
        start_time = time.time()

        try:
            for epoch in range(self.current_epoch, self.config.epochs):
                self.current_epoch = epoch
                epoch_start = time.time()

                # Training
                train_metrics = self.train_epoch()
                training_history["train_loss"].append(train_metrics["train_loss"])

                # Validation
                if (epoch + 1) % self.config.val_every == 0:
                    val_metrics = self.validate()
                    training_history["val_loss"].append(val_metrics["val_loss"])

                    # Early stopping check
                    if val_metrics["val_loss"] < self.best_val_loss - self.config.min_delta:
                        self.best_val_loss = val_metrics["val_loss"]
                        self.patience_counter = 0

                        # Save best model
                        best_path = Path(self.base_config.weight_path) / f"best_{self.model_name}.pth"
                        save_checkpoint(
                            self.model, self.optimizer, epoch, val_metrics["val_loss"],
                            best_path, self.scheduler, {"best_model": True}
                        )
                    else:
                        self.patience_counter += 1

                    self.logger.info(
                        f"Epoch {epoch + 1}: Train Loss = {train_metrics['train_loss']:.4f}, "
                        f"Val Loss = {val_metrics['val_loss']:.4f}, "
                        f"Best Val Loss = {self.best_val_loss:.4f}"
                    )

                    # Early stopping
                    if self.patience_counter >= self.config.patience:
                        self.logger.info(f"Early stopping at epoch {epoch + 1}")
                        break

                # Learning rate scheduling
                self.scheduler.step()

                # Periodic checkpointing
                if (epoch + 1) % self.config.save_every == 0:
                    checkpoint_path = Path(self.base_config.weight_path) / f"{self.model_name}_epoch_{epoch + 1:03d}.pth"
                    save_checkpoint(
                        self.model, self.optimizer, epoch,
                        train_metrics["train_loss"], checkpoint_path, self.scheduler
                    )

                epoch_time = time.time() - epoch_start
                self.logger.info(f"Epoch {epoch + 1} completed in {epoch_time:.2f}s")

        except KeyboardInterrupt:
            self.logger.info("Training interrupted by user")
        except Exception as e:
            self.logger.error(f"Training failed: {e}")
            raise

        total_time = time.time() - start_time
        self.logger.info(f"Training completed in {total_time:.2f}s")

        return {
            "history": training_history,
            "best_val_loss": self.best_val_loss,
            "total_epochs": self.current_epoch + 1,
            "total_time": total_time
        }

    def _move_batch_to_device(self, batch):
        """Move batch data to the appropriate device."""
        if isinstance(batch, dict):
            return {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                   for k, v in batch.items()}
        else:
            return batch.to(self.device)

    def _compute_loss(self, batch) -> torch.Tensor:
        """
        Compute loss for a batch. Override in subclasses for specific models.

        Args:
            batch: Batch data

        Returns:
            Loss tensor
        """
        # This is a generic implementation - should be overridden by specific trainers
        if hasattr(batch, 'y'):
            # For PyTorch Geometric data
            predictions = self.model(batch)
            targets = batch.y.view(-1, predictions.shape[-1]).float()
        elif isinstance(batch, dict) and 'y' in batch:
            # For dictionary-based batches
            predictions = self.model(batch)
            targets = batch['y'].float()
        else:
            raise NotImplementedError("Loss computation not implemented for this batch format")

        return nn.functional.mse_loss(predictions, targets)