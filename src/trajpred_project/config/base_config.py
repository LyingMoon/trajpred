"""Base configuration classes using dataclasses and environment variables."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# Project root directory
_ROOT = Path(__file__).resolve().parents[4]


@dataclass
class BaseConfig:
    """Base configuration with common paths and settings."""

    # Data paths
    data_path: str = os.getenv('NUPLAN_DATA_PATH', str(_ROOT / 'data' / 'nuplan' / 'splits' / 'mini'))
    map_path: str = os.getenv('NUPLAN_MAP_PATH', str(_ROOT / 'data' / 'nuplan' / 'maps'))
    save_path: str = os.getenv('NUPLAN_SAVE_PATH', str(_ROOT / 'data' / 'processed'))
    weight_path: str = os.getenv('MODEL_WEIGHTS_PATH', str(_ROOT / 'models' / 'weights'))

    # Map settings
    map_version: str = os.getenv('NUPLAN_MAP_VERSION', 'nuplan-maps-v1.0')

    # General settings
    seed: int = 42
    device: str = 'cuda' if os.getenv('CUDA_VISIBLE_DEVICES') else 'auto'

    def __post_init__(self):
        """Create directories if they don't exist."""
        for path_attr in ['save_path', 'weight_path']:
            path = Path(getattr(self, path_attr))
            path.mkdir(parents=True, exist_ok=True)