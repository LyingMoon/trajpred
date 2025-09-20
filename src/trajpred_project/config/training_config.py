"""Training configuration settings."""

from dataclasses import dataclass


@dataclass
class TrainingConfig:
    """Configuration for model training."""

    # Training hyperparameters
    epochs: int = 30
    batch_size: int = 1
    learning_rate: float = 0.001

    # Learning rate scheduling
    decay_lr_every: int = 10
    decay_lr_factor: float = 0.3

    # Logging and validation
    show_every: int = 10
    val_every: int = 5
    save_every: int = 10

    # Data loading
    num_workers: int = 4
    pin_memory: bool = True
    shuffle: bool = True

    # Regularization
    weight_decay: float = 1e-4
    gradient_clip_val: Optional[float] = 1.0

    # Early stopping
    patience: int = 10
    min_delta: float = 1e-6