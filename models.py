"""Method A: pretrained MobileNetV2, frozen, new last layer.
Method B: small CNN trained from scratch."""
import torch.nn as nn
from torchvision import models


def make_transfer_model(n_classes):
    m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    for p in m.features.parameters():
        p.requires_grad = False
    m.classifier[1] = nn.Linear(m.last_channel, n_classes)   # 1280 -> n_classes
    return m


def frozen_part(model):
    """The frozen backbone, which must stay in eval mode during training."""
    return getattr(model, "features", None) if isinstance(model, models.MobileNetV2) else None


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class ScratchCNN(nn.Module):
    """224 -> 112 -> 56 -> 28 -> 14 -> 7, then global average pooling and a linear layer."""
    def __init__(self, n_classes):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32), conv_block(32, 64), conv_block(64, 128),
            conv_block(128, 256), conv_block(256, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)).flatten(1))


def make_scratch_cnn(n_classes):
    return ScratchCNN(n_classes)


MODELS = {"A": make_transfer_model, "B": make_scratch_cnn}
DEFAULT_EPOCHS = {"A": 15, "B": 40}   # B needs more epochs from random weights
