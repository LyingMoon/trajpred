import torch
import torch.nn as nn
import torch.nn.functional as F
from trajpred_project.vector_transformer.utils import config

class TrajPredMLP(nn.Module):
    """Predict one feature trajectory, in offset format"""

    def __init__(self, in_channels, out_channels, hidden_unit):
        super(TrajPredMLP, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, hidden_unit),
            nn.LayerNorm(hidden_unit),
            nn.ReLU(),
            nn.Linear(hidden_unit, out_channels)
        )

        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(
                    layer.weight, 
                    nonlinearity='relu'
                )

    def forward(self, x):
        return self.mlp(x)

class TransformerModel(nn.Module):
    """
    Transformer-based model for trajectory prediction
    """

    def __init__(
        self, 
        in_channels, 
        out_channels, 
        num_layers=6, 
        hidden_dim=128, 
        num_heads=8, 
        traj_pred_mlp_width=64
    ):
        super(TransformerModel, self).__init__()
        self.embedding = nn.Linear(in_channels, hidden_dim)
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * 4,
                dropout=0.1,
                batch_first=True
            ),
            num_layers=num_layers
        )

        self.traj_pred_mlp = TrajPredMLP(
            hidden_dim, 
            out_channels, 
            traj_pred_mlp_width
        )

    def forward(self, x, batch_sizes):
        """
        args:
            x: Input features [sum(batch_sizes), in_channels]
            batch_sizes: List of sequence lengths for each item in the batch
        returns:
            output: Trajectory predictions [batch_size, NUM_FUTURE_POSES * 2]
        """
        batch_size = len(batch_sizes)
        
        # Project input to transformer dimension
        x = self.embedding(x)
        
        # Split batch according to batch_sizes
        x_split = torch.split(x, batch_sizes)
        
        # Pad sequences to same length
        max_len = max(len(seq) for seq in x_split)
        x_padded = torch.stack([
            torch.cat([
                seq,
                torch.zeros(max_len - len(seq), seq.size(1), device=seq.device)
            ]) if len(seq) < max_len else seq
            for seq in x_split
        ])
        
        # Create padding mask
        padding_mask = torch.cat([
            torch.cat([
                torch.zeros(len(seq), dtype=torch.bool, device=x.device),
                torch.ones(max_len - len(seq), dtype=torch.bool, device=x.device)
            ]) if len(seq) < max_len else torch.zeros(max_len, dtype=torch.bool, device=x.device)
            for seq in x_split
        ]).view(batch_size, max_len)
        
        # Pass through transformer encoder
        transformer_output = self.transformer_encoder(
            x_padded,
            src_key_padding_mask=padding_mask
        )
        
        # Use global pooling to get a single vector per sequence
        pooled_output = transformer_output.sum(1) / (~padding_mask).sum(1).unsqueeze(1)
        
        # Project to output dimension [batch_size, NUM_FUTURE_POSES * 2]
        output = self.traj_pred_mlp(pooled_output)
        
        return output
