"""
Models package for Navier-Stokes solver.
"""

from models.mlp import MLP
from models.cnn import SimplifiedSpectralConv2d
from models.fno import SimpleFNO2d
from models.hybrid import RobustHybridModel

__all__ = ['MLP', 'SimplifiedSpectralConv2d', 'SimpleFNO2d', 'RobustHybridModel']
