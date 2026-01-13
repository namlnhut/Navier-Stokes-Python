"""
MLP module for PINN component.
"""

import torch
import torch.nn as nn
from typing import List


class MLP(nn.Module):
    """
    Multi-layer perceptron for PINN component.

    Args:
        layers: List of layer sizes.
    """
    def __init__(self, layers: List[int]):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(len(layers) - 1):
            self.layers.append(nn.Linear(layers[i], layers[i+1]))

    def forward(self, x):
        for i, layer in enumerate(self.layers[:-1]):
            x = torch.tanh(layer(x))
        x = self.layers[-1](x)
        return x