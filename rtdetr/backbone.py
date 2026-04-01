import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights

class ResNetBackbone(nn.Module):
    """
    ResNet50 backbone that extracts multi-scale features.
    Returns features from layers C3, C4, C5.
    """
    def __init__(self, pretrained=True):
        super().__init__()
        if pretrained:
            resnet = resnet50(weights=ResNet50_Weights.DEFAULT)
        else:
            resnet = resnet50(weights=None)

        # Split ResNet into stages
        self.layer0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1 = resnet.layer1  # stride 4,  channels 256
        self.layer2 = resnet.layer2  # stride 8,  channels 512
        self.layer3 = resnet.layer3  # stride 16, channels 1024
        self.layer4 = resnet.layer4  # stride 32, channels 2048

        # Output channels for C3, C4, C5
        self.out_channels = [512, 1024, 2048]

    def forward(self, x):
        x = self.layer0(x)
        x = self.layer1(x)
        c3 = self.layer2(x)   # 1/8
        c4 = self.layer3(c3)  # 1/16
        c5 = self.layer4(c4)  # 1/32
        return [c3, c4, c5]