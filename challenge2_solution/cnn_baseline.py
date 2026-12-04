"""
A deliberately small CNN baseline over raw resized pixels, used as the
"heavier" comparison point against the hand-engineered feature pipeline in
feature_extractor.py. Both operate on the same CANONICAL_SIZE input so the
comparison isolates the effect of feature engineering itself, not a
difference in input resolution.
"""
import torch
import torch.nn as nn

from feature_extractor import CANONICAL_SIZE  # (128, 128)


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(16, 16, kernel_size=3, stride=2, padding=1)
        self.act = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(16, 1)

    def forward(self, x):
        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))
        x = self.act(self.conv3(x))
        x = self.pool(x).flatten(1)
        return self.fc(x).squeeze(-1)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def conv_macs(h_out, w_out, c_out, c_in, k):
    return h_out * w_out * c_out * c_in * k * k


def cnn_forward_macs():
    """Analytic MAC count for TinyCNN at CANONICAL_SIZE input, for the resource benchmark."""
    w, h = CANONICAL_SIZE
    h1, w1 = h // 2, w // 2
    h2, w2 = h1 // 2, w1 // 2
    h3, w3 = h2 // 2, w2 // 2
    macs = 0
    macs += conv_macs(h1, w1, 8, 3, 3)
    macs += conv_macs(h2, w2, 16, 8, 3)
    macs += conv_macs(h3, w3, 16, 16, 3)
    macs += 16 * 1  # fc
    return macs
