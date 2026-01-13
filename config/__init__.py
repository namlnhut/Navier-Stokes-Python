"""
Configuration package for Navier-Stokes solver.
"""

from config.config import (
    device,
    logger,
    PROJECT_ROOT,
    CHECKPOINTS_DIR,
    RESULTS_DIR,
    DEFAULT_MODEL_PATH,
    DEFAULT_PLOTS_PATH,
    DEFAULT_ML_PLOTS_PATH,
    DEFAULT_LOG_PATH
)

__all__ = [
    'device',
    'logger',
    'PROJECT_ROOT',
    'CHECKPOINTS_DIR',
    'RESULTS_DIR',
    'DEFAULT_MODEL_PATH',
    'DEFAULT_PLOTS_PATH',
    'DEFAULT_ML_PLOTS_PATH',
    'DEFAULT_LOG_PATH'
]
