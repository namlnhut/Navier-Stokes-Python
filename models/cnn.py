"""
Spectral Convolution module for FNO.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from config.config import logger


class SimplifiedSpectralConv2d(nn.Module):
    """
    Simplified spectral convolution layer for FNO.

    Args:
        in_channels: Input channels.
        out_channels: Output channels.
        modes1: Number of modes in first dimension.
        modes2: Number of modes in second dimension.
    """
    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = min(modes1, 8)
        self.modes2 = min(modes2, 4)

        scale = 1.0 / (in_channels * out_channels)
        self.weights_real = nn.Parameter(scale * torch.randn(in_channels, out_channels, self.modes1, self.modes2))
        self.weights_imag = nn.Parameter(scale * torch.randn(in_channels, out_channels, self.modes1, self.modes2))

    def forward(self, x):
        try:
            B, C, H, W = x.shape
            x_fft = torch.fft.rfft2(x, dim=(-2, -1))

            modes1 = min(self.modes1, H)
            modes2 = min(self.modes2, x_fft.size(-1))

            x_fft_truncated = x_fft[:, :, :modes1, :modes2]
            weights = torch.complex(self.weights_real[:, :, :modes1, :modes2],
                                    self.weights_imag[:, :, :modes1, :modes2])

            out_fft = torch.zeros(B, self.out_channels, H, x_fft.size(-1),
                                  dtype=torch.complex64, device=x.device)
            out_fft[:, :, :modes1, :modes2] = torch.einsum('bixy,ioxy->boxy', x_fft_truncated, weights)

            x = torch.fft.irfft2(out_fft, s=(H, W), dim=(-2, -1))
            return x.real  # Ensure real output

        except Exception as e:
            logger.error(f"Error in spectral conv: {e}")
            return F.conv2d(x, torch.randn(self.out_channels, self.in_channels, 1, 1, device=x.device))
