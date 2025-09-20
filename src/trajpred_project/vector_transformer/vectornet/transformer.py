import torch
import torch.nn as nn

class TransformerSelfAttentionLayer(nn.Module):
    def __init__(self, in_channels, global_graph_width=64, nhead=8):
        super().__init__()
        self.input_fc = nn.Linear(in_channels, global_graph_width)
        self.transformer = nn.TransformerEncoderLayer(
            d_model=global_graph_width,
            nhead=nhead,
            dim_feedforward=global_graph_width,
            dropout=0.0,
            activation='relu',
            batch_first=True,
        )

    def forward(self, x):
        # x: (B, N, D)
        x_proj = self.input_fc(x)  # (B, N, global_graph_width)
        out = self.transformer(x_proj)  # (B, N, global_graph_width)
        return out + x_proj  # Residual connection

# moved to trajpred_project.vector_transformer.vectornet
