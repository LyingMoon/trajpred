from typing import List
# moved to trajpred_project.channel_vit_hybridnet

import timm
import torch
import torch.nn as nn
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.planning.training.modeling.torch_module_wrapper import TorchModuleWrapper
from nuplan.planning.training.modeling.types import FeaturesType, TargetsType
from nuplan.planning.training.preprocessing.feature_builders.abstract_feature_builder import AbstractFeatureBuilder
from nuplan.planning.training.preprocessing.features.raster import Raster
from nuplan.planning.training.preprocessing.features.trajectory import Trajectory
from nuplan.planning.training.preprocessing.target_builders.abstract_target_builder import AbstractTargetBuilder


def convert_predictions_to_trajectory(predictions: torch.Tensor) -> torch.Tensor:
    """
    Convert predictions tensor to Trajectory.data shape
    :param predictions: tensor from network
    :return: data suitable for Trajectory
    """
    num_batches = predictions.shape[0]
    return predictions.view(num_batches, -1, Trajectory.state_size())

class SingleChannelViT(nn.Module):
    def __init__(self, image_size=224, patch_size=16, embed_dim=128, depth=4, heads=4):
        super().__init__()
        self.patch_embed = nn.Conv2d(1, embed_dim, kernel_size=patch_size, stride=patch_size)
        num_patches = (image_size // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=heads)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)

    def forward(self, x):  # x: (B, 1, H, W)
        x = self.patch_embed(x)  # (B, D, H', W')
        x = x.flatten(2).transpose(1, 2)  # (B, N, D)
        x = x + self.pos_embed[:, :x.size(1)]
        return self.transformer(x)  # (B, N, D)



class TransformerModel(TorchModuleWrapper):
    """
    Wrapper around raster-based CNN model that consumes ego, agent and map data in rasterized format
    and regresses ego's future trajectory.
    """

    def __init__(
        self,
        feature_builders: List[AbstractFeatureBuilder],
        target_builders: List[AbstractTargetBuilder],
        model_name: str,
        pretrained: bool,
        num_input_channels: int,
        num_features_per_pose: int,
        future_trajectory_sampling: TrajectorySampling,
        embed_dim:int
    ):
        """
        Initialize model.
        :param feature_builders: list of builders for features
        :param target_builders: list of builders for targets
        :param model_name: name of the model (e.g. resnet_50, efficientnet_b3)
        :param pretrained: whether the model will be pretrained
        :param num_input_channels: number of input channel of the raster model.
        :param num_features_per_pose: number of features per single pose
        :param future_trajectory_sampling: parameters of predicted trajectory
        """
        super().__init__(
            feature_builders=feature_builders,
            target_builders=target_builders,
            future_trajectory_sampling=future_trajectory_sampling,
        )
        
        self.num_channels = num_input_channels

        self.channel_vits = nn.ModuleList([
            SingleChannelViT()
            for _ in range(num_input_channels)
        ])

        self.cross_channel_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=embed_dim, nhead=4), num_layers=2
        )

        num_output_features = future_trajectory_sampling.num_poses * num_features_per_pose
        # self._model = timm.create_model(model_name, pretrained=pretrained, num_classes=0, in_chans=num_input_channels)
        
        self.mlp_head = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.ReLU(),
            nn.Linear(128, future_trajectory_sampling.num_poses * (num_features_per_pose-2))
        )

        base_model = timm.create_model(model_name, pretrained=pretrained, num_classes=0, in_chans=num_input_channels)
        self._model = nn.Sequential(
            base_model,
            nn.Linear(base_model.num_features, num_input_channels),        # 可以换成 TransformerEncoder 或 attention 模块
            nn.ReLU(),
            nn.Linear(num_input_channels, future_trajectory_sampling.num_poses * (num_features_per_pose - 1))
        )

        # mlp = torch.nn.Linear(in_features=num_input_channels, out_features=num_output_features)

        # if hasattr(self._model, 'classifier'):
        #     self._model.classifier = mlp
        # elif hasattr(self._model, 'fc'):
        #     self._model.fc = mlp
        # else:
        #     raise NameError('Expected output layer named "classifier" or "fc" in model')

    def forward(self, features: FeaturesType) -> TargetsType:
        """
        Predict
        :param features: input features containing
                        {
                            "raster": Raster,
                        }
        :return: targets: predictions from network
                        {
                            "trajectory": Trajectory,
                        }
        """
        raster: Raster = features["raster"]
        predictions_CNN = self._model.forward(raster.data)

        B, C, H, W = raster.data.shape

        channel_outputs = [self.channel_vits[i](raster.data[:, i:i+1, :, :]) for i in range(C)]
        pooled = [x.mean(dim=1) for x in channel_outputs]
        stacked = torch.stack(pooled, dim=1)  # (B, C, D)
        fused = self.cross_channel_transformer(stacked.transpose(0, 1)).transpose(0, 1)  # (B, C, D)
        fused_feature = fused.mean(dim=1)  # (B, D)
        predictions_Transformer = self.mlp_head(fused_feature)

        predictions = torch.cat([predictions_CNN, predictions_Transformer], dim=1)


        # predictions = self._model.forward(raster.data)

        return {"trajectory": Trajectory(data=convert_predictions_to_trajectory(predictions))}
