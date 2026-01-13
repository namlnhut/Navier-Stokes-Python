"""
Hybrid PINN-FNO model combining physics-informed and data-driven approaches.
"""

import torch
import torch.nn as nn
from typing import List
from models.mlp import MLP
from models.fno import SimpleFNO2d


class RobustHybridModel(nn.Module):
    """
    Hybrid PINN-FNO model for Navier-Stokes.

    Args:
        pinn_layers: Layers for PINN MLP.
        modes1: FNO modes1.
        modes2: FNO modes2.
        width: FNO width.
        fno_weight: Weight for FNO component.
    """
    def __init__(self, pinn_layers: List[int] = [3, 32, 32, 3], modes1: int = 2, modes2: int = 2, width: int = 8, fno_weight: float = 0.1):
        super().__init__()
        self.pinn = MLP(pinn_layers)
        self.fno = SimpleFNO2d(width, modes1, modes2)
        self.fno_weight = fno_weight

        # Learnable log weights for loss balancing
        self.log_weights = nn.Parameter(torch.log(torch.tensor([1.0, 1.0, 1.0, 0.1])))  # Balanced initial: data, physics, boundary, reg

    def forward(self, x):
        batch, nx, ny, _ = x.shape
        x_flat = x.reshape(-1, 3)
        pinn_out = self.pinn(x_flat).reshape(batch, nx, ny, 3)

        # FNO expects (batch, 3, nx, ny)
        x_fno = x.permute(0, 3, 1, 2)  # (batch, 3, nx, ny)
        fno_out = self.fno(x_fno)

        return pinn_out + self.fno_weight * fno_out
