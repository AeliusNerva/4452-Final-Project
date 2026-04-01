import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from .utils import MLP, inverse_sigmoid


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)

    def forward(self, query, key, value, key_padding_mask=None, attn_mask=None):
        return self.attn(query, key, value,
                         key_padding_mask=key_padding_mask,
                         attn_mask=attn_mask)[0]


class DeformableTransformerDecoderLayer(nn.Module):
    """
    Single transformer decoder layer with cross-attention and self-attention.
    """
    def __init__(self, d_model=256, n_heads=8, dim_feedforward=1024, dropout=0.0):
        super().__init__()

        # Self attention
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # Cross attention
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

        # FFN
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout3 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)

        self.activation = nn.ReLU()

    def forward(self, tgt, memory, tgt_mask=None, memory_key_padding_mask=None):
        # Self attention
        q = k = tgt
        tgt2 = self.self_attn(q, k, tgt, attn_mask=tgt_mask)[0]
        tgt = self.norm1(tgt + self.dropout1(tgt2))

        # Cross attention
        tgt2 = self.cross_attn(tgt, memory, memory,
                                key_padding_mask=memory_key_padding_mask)[0]
        tgt = self.norm2(tgt + self.dropout2(tgt2))

        # FFN
        tgt2 = self.linear2(self.dropout3(self.activation(self.linear1(tgt))))
        tgt = self.norm3(tgt + tgt2)

        return tgt


class RTDETRDecoder(nn.Module):
    """
    RT-DETR Transformer Decoder.
    Predicts bounding boxes and class labels from learned queries.
    """
    def __init__(self,
                 num_classes,
                 hidden_dim=256,
                 num_queries=300,
                 num_decoder_layers=6,
                 num_heads=8,
                 dim_feedforward=1024,
                 dropout=0.0):
        super().__init__()

        self.num_queries = num_queries
        self.hidden_dim = hidden_dim

        # Learnable queries
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.query_pos = nn.Embedding(num_queries, hidden_dim)

        # Decoder layers
        self.layers = nn.ModuleList([
            DeformableTransformerDecoderLayer(hidden_dim, num_heads, dim_feedforward, dropout)
            for _ in range(num_decoder_layers)
        ])

        # Prediction heads (one per decoder layer for auxiliary losses)
        self.class_embed = nn.ModuleList([
            nn.Linear(hidden_dim, num_classes) for _ in range(num_decoder_layers)
        ])
        self.bbox_embed = nn.ModuleList([
            MLP(hidden_dim, hidden_dim, 4, 3) for _ in range(num_decoder_layers)
        ])

        # Reference points (initial anchor positions)
        self.reference_points = nn.Linear(hidden_dim, 2)

    def forward(self, memory_list):
        """
        Args:
            memory_list: list of [B, C, H, W] feature maps
        Returns:
            outputs_class: [num_layers, B, num_queries, num_classes]
            outputs_coord: [num_layers, B, num_queries, 4]  (cx, cy, w, h) normalized
        """
        B = memory_list[0].shape[0]
        device = memory_list[0].device

        # Flatten and concatenate all feature maps
        memory_flat = []
        for feat in memory_list:
            B, C, H, W = feat.shape
            feat_flat = feat.flatten(2).transpose(1, 2)  # [B, HW, C]
            memory_flat.append(feat_flat)
        memory = torch.cat(memory_flat, dim=1)  # [B, sum(HW), C]

        # Initialize queries
        tgt = self.query_embed.weight.unsqueeze(0).expand(B, -1, -1)
        query_pos = self.query_pos.weight.unsqueeze(0).expand(B, -1, -1)

        # Initial reference points
        reference = self.reference_points(query_pos).sigmoid()  # [B, num_queries, 2]

        outputs_classes = []
        outputs_coords = []

        for i, layer in enumerate(self.layers):
            tgt = layer(tgt + query_pos, memory)

            # Predict class and box
            outputs_class = self.class_embed[i](tgt)
            tmp = self.bbox_embed[i](tgt)

            # Add reference points to box predictions
            new_reference = (tmp[..., :2] + inverse_sigmoid(reference)).sigmoid()
            outputs_coord = torch.cat([new_reference, tmp[..., 2:].sigmoid()], dim=-1)

            outputs_classes.append(outputs_class)
            outputs_coords.append(outputs_coord)

        return torch.stack(outputs_classes), torch.stack(outputs_coords)