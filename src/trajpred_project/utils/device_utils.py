"""Device utilities for PyTorch models."""

import torch
import logging
from typing import Union

logger = logging.getLogger(__name__)


def get_device(device_str: str = "auto") -> torch.device:
    """
    Get the appropriate device for training/inference.

    Args:
        device_str: Device specification ("auto", "cpu", "cuda", "cuda:0", etc.)

    Returns:
        PyTorch device object

    Raises:
        RuntimeError: If specified CUDA device is not available
    """
    if device_str == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
            logger.info(f"Using CUDA device: {torch.cuda.get_device_name()}")
        else:
            device = torch.device("cpu")
            logger.info("CUDA not available, using CPU")
    elif device_str == "cpu":
        device = torch.device("cpu")
        logger.info("Using CPU device")
    elif device_str.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available but CUDA device requested")
        device = torch.device(device_str)
        logger.info(f"Using CUDA device: {device}")
    else:
        raise ValueError(f"Invalid device specification: {device_str}")

    return device


def move_to_device(obj: Union[torch.Tensor, dict, list], device: torch.device):
    """
    Recursively move tensors to the specified device.

    Args:
        obj: Object to move (tensor, dict, or list containing tensors)
        device: Target device

    Returns:
        Object with tensors moved to device
    """
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    elif isinstance(obj, dict):
        return {key: move_to_device(value, device) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [move_to_device(item, device) for item in obj]
    else:
        return obj