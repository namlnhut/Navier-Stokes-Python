"""
Utilities package for Navier-Stokes solver.
"""

from utils.data_utils import create_poiseuille_data
from utils.loss import compute_physics_loss, compute_boundary_loss, compute_total_loss
from utils.train_utils import train_model
from utils.tuning import objective
from utils.eval import infer_and_evaluate
from utils.general import aggressive_memory_cleanup, safe_execution
from utils.loggers import MetricsLogger, ExperimentLogger, ProgressTracker, TrainingReporter
from utils.arguments import (
    ExperimentConfig,
    ModelConfig,
    TrainingConfig,
    DataConfig,
    OptimizationConfig,
    PathConfig,
    parse_arguments,
    get_default_config,
    print_config,
    get_quick_test_config,
    get_full_training_config,
    get_evaluation_config
)
from utils.visualization import (
    plot_training_history,
    plot_flow_field_comparison,
    plot_error_analysis,
    plot_convergence_analysis,
    save_all_plots
)

__all__ = [
    # Data
    'create_poiseuille_data',
    # Loss
    'compute_physics_loss',
    'compute_boundary_loss',
    'compute_total_loss',
    # Training
    'train_model',
    'objective',
    # Evaluation
    'infer_and_evaluate',
    # Utilities
    'aggressive_memory_cleanup',
    'safe_execution',
    # Logging
    'MetricsLogger',
    'ExperimentLogger',
    'ProgressTracker',
    'TrainingReporter',
    # Configuration
    'ExperimentConfig',
    'ModelConfig',
    'TrainingConfig',
    'DataConfig',
    'OptimizationConfig',
    'PathConfig',
    'parse_arguments',
    'get_default_config',
    'print_config',
    'get_quick_test_config',
    'get_full_training_config',
    'get_evaluation_config',
    # Visualization
    'plot_training_history',
    'plot_flow_field_comparison',
    'plot_error_analysis',
    'plot_convergence_analysis',
    'save_all_plots'
]
