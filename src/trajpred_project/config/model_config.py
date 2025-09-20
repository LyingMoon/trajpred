"""Model configuration settings."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class VectorNetConfig:
    """Configuration for VectorNet model."""

    in_channels: int = 8
    num_subgraph_layers: int = 3
    num_global_graph_layer: int = 1
    subgraph_width: int = 64
    global_graph_width: int = 64
    traj_pred_mlp_width: int = 64


@dataclass
class TransformerConfig:
    """Configuration for Transformer model."""

    in_channels: int = 8
    num_layers: int = 6
    hidden_dim: int = 128
    num_heads: int = 8
    traj_pred_mlp_width: int = 64
    dropout: float = 0.1


@dataclass
class RasterModelConfig:
    """Configuration for Raster-based CNN model."""

    model_name: str = "resnet18"
    pretrained: bool = True
    num_input_channels: int = 8
    num_features_per_pose: int = 3  # x, y, heading


@dataclass
class ModelConfig:
    """Main model configuration container."""

    model_type: str = "vectornet"  # "vectornet", "transformer", "raster"
    vectornet: VectorNetConfig = VectorNetConfig()
    transformer: TransformerConfig = TransformerConfig()
    raster: RasterModelConfig = RasterModelConfig()

    def get_model_config(self):
        """Get the appropriate model configuration based on model_type."""
        if self.model_type == "vectornet":
            return self.vectornet
        elif self.model_type == "transformer":
            return self.transformer
        elif self.model_type == "raster":
            return self.raster
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")