import torch
import torch.nn as nn
from .backbone import ResNetBackbone
from .utils import HybridEncoder, PositionEmbeddingSine
from .decoder import RTDETRDecoder


class RTDETR(nn.Module):
    """
    Full RT-DETR model:
      Backbone → Hybrid Encoder (FPN) → Transformer Decoder → Predictions
    """
    def __init__(self,
                 num_classes=15,
                 hidden_dim=256,
                 num_queries=300,
                 num_decoder_layers=6,
                 pretrained_backbone=True):
        super().__init__()

        self.backbone = ResNetBackbone(pretrained=pretrained_backbone)
        self.encoder = HybridEncoder(self.backbone.out_channels, hidden_dim)
        self.decoder = RTDETRDecoder(
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            num_queries=num_queries,
            num_decoder_layers=num_decoder_layers
        )
        self.pos_embed = PositionEmbeddingSine(hidden_dim // 2)
        self.num_classes = num_classes

    def forward(self, images):
        """
        Args:
            images: [B, 3, H, W] tensor
        Returns:
            dict with 'pred_logits' and 'pred_boxes' (stacked over decoder layers)
        """
        # Backbone features
        features = self.backbone(images)

        # Encode with FPN
        memory_list = self.encoder(features)

        # Decode
        pred_logits, pred_boxes = self.decoder(memory_list)

        return {
            'pred_logits': pred_logits,  # [num_layers, B, num_queries, num_classes]
            'pred_boxes': pred_boxes     # [num_layers, B, num_queries, 4]
        }


def build_rtdetr(num_classes=15, **kwargs):
    return RTDETR(num_classes=num_classes, **kwargs)