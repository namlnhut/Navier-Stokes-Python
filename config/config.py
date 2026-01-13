"""
Configuration module for Navier-Stokes solver.
Contains device setup, logging configuration, and environment variables.
"""

import os
import torch
import logging

# Environment configuration
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

# Device configuration
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# Logging configuration
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Project root directory
import pathlib
PROJECT_ROOT = pathlib.Path(__file__).parent.parent.absolute()

# Create directories if they don't exist
CHECKPOINTS_DIR = PROJECT_ROOT / 'checkpoints'
RESULTS_DIR = PROJECT_ROOT / 'results'
CHECKPOINTS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# Default paths
DEFAULT_MODEL_PATH = str(CHECKPOINTS_DIR / 'navier_stokes_model.pt')
DEFAULT_PLOTS_PATH = str(RESULTS_DIR / 'flow_plots.png')
DEFAULT_ML_PLOTS_PATH = str(RESULTS_DIR / 'ml_plots.png')
DEFAULT_LOG_PATH = str(RESULTS_DIR / 'run_log.json')
