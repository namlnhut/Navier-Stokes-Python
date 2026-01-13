"""
Fourier Neural Operator (FNO) module.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.cnn import SimplifiedSpectralConv2d


class SimpleFNO2d(nn.Module):
    """
    Simplified 2D Fourier Neural Operator.

    Args:
        width: Width of FNO layers.
        modes1: Modes in first dimension.
        modes2: Number of modes in second dimension.
    """
    def __init__(self, width: int, modes1: int, modes2: int):
        super().__init__()
        self.width = width
        self.padding = 0
        self.modes1 = modes1
        self.modes2 = modes2

        self.fc0 = nn.Linear(3, width)  # (batch*nx*ny, 3) -> (batch*nx*ny, width)
        self.conv0 = SimplifiedSpectralConv2d(width, width, modes1, modes2)
        self.w0 = nn.Conv2d(width, width, 1)
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, 3)

    def forward(self, x):
        """
        Forward pass of the Simplified 2D Fourier Neural Operator.

        Args:
            x: Input tensor of shape (batch, 3, nx, ny).

        Returns:
            Output tensor of shape (batch, nx, ny, 3).
        """
        batch, channels, nx, ny = x.shape
        x_flat = x.permute(0, 2, 3, 1).reshape(batch * nx * ny, channels)  # (batch*nx*ny, 3)
        x = self.fc0(x_flat)  # (batch*nx*ny, width)
        x = x.view(batch, self.width, nx, ny)  # (batch, width, nx, ny)
        x = F.pad(x, [0, self.padding, 0, self.padding])
        x1 = self.conv0(x)
        x2 = self.w0(x)
        x = x1 + x2
        x = x.view(batch, -1, self.width)  # (batch, nx*ny, width)
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        x = x.view(batch, nx, ny, 3)  # (batch, nx, ny, 3)
        return x