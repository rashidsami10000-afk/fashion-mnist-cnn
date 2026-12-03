"""CNN architecture."""

from __future__ import annotations

import torch.nn as nn


def _conv_block(cin: int, cout: int):
    return [
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    ]


class FashionCNN(nn.Module):
    """Four conv blocks (32-64-128-256) + global average pooling + dropout head."""

    def __init__(self, n_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            *_conv_block(1, 32),
            *_conv_block(32, 64),
            *_conv_block(64, 128),
            *_conv_block(128, 256),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))
