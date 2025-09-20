"""Configuration module for trajectory prediction project."""

from .base_config import BaseConfig
from .data_config import DataConfig
from .model_config import ModelConfig
from .training_config import TrainingConfig

__all__ = ["BaseConfig", "DataConfig", "ModelConfig", "TrainingConfig"]