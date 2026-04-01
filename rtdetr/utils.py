import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def inverse_sigmoid(x, eps=1e-5):
    x = x.clamp(min=0, max=1)
    x1 = x.clamp(min=eps)
    x2 = (1 - x).clamp(min=eps)
    return torch.log(x1 / x2)


class MLP(nn.Module):
    """Simple multi-layer perceptron."""
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
        )

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


class PositionEmbeddingSine(nn.Module):
    """
    Sinusoidal positional encoding for 2D feature maps.
    """
    def __init__(self, num_pos_feats=128, temperature=10000, normalize=True):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        self.scale = 2 * math.pi

    def forward(self, x):
        B, C, H, W = x.shape
        mask = torch.zeros(B, H, W, dtype=torch.bool, device=x.device)

        not_mask = ~mask
        y_embed = not_mask.cumsum(1, dtype=torch.float32)
        x_embed = not_mask.cumsum(2, dtype=torch.float32)

        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t

        pos_x = torch.stack([pos_x[:, :, :, 0::2].sin(),
                              pos_x[:, :, :, 1::2].cos()], dim=4).flatten(3)
        pos_y = torch.stack([pos_y[:, :, :, 0::2].sin(),
                              pos_y[:, :, :, 1::2].cos()], dim=4).flatten(3)

        pos = torch.cat([pos_y, pos_x], dim=3).permute(0, 3, 1, 2)
        return pos


class HybridEncoder(nn.Module):
    """
    Feature Pyramid Network + Cross-Scale Fusion.
    Projects backbone features to uniform hidden_dim.
    """
    def __init__(self, in_channels, hidden_dim=256):
        super().__init__()
        self.input_proj = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, hidden_dim, 1),
                nn.BatchNorm2d(hidden_dim)
            ) for c in in_channels
        ])

        # Top-down FPN connections
        self.fpn_lateral = nn.ModuleList([
            nn.Conv2d(hidden_dim, hidden_dim, 1)
            for _ in range(len(in_channels) - 1)
        ])
        self.fpn_output = nn.ModuleList([
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1)
            for _ in range(len(in_channels) - 1)
        ])

    def forward(self, features):
        # Project all features to hidden_dim
        projs = [proj(f) for proj, f in zip(self.input_proj, features)]

        # Top-down FPN fusion
        out = [projs[-1]]
        for i in range(len(projs) - 2, -1, -1):
            upsampled = F.interpolate(out[0], size=projs[i].shape[-2:], mode='nearest')
            fused = projs[i] + self.fpn_lateral[i](upsampled)
            out.insert(0, self.fpn_output[i](fused))

        return out  # List of [B, hidden_dim, H, W]