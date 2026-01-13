"""
Argument parser and configuration management for Navier-Stokes solver.
Handles command-line arguments, hyperparameters, and training configuration.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field, asdict

from config.config import (
    device,
    PROJECT_ROOT,
    CHECKPOINTS_DIR,
    RESULTS_DIR,
    DEFAULT_MODEL_PATH
)


@dataclass
class ModelConfig:
    """Model architecture configuration."""

    # PINN configuration
    pinn_layers: List[int] = field(default_factory=lambda: [3, 32, 32, 3])
    pinn_activation: str = "tanh"

    # FNO configuration
    fno_width: int = 8
    fno_modes1: int = 2
    fno_modes2: int = 2

    # Hybrid model configuration
    fno_weight: float = 0.1

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class TrainingConfig:
    """Training configuration."""

    # Optimization
    epochs: int = 500
    learning_rate: float = 1e-3
    optimizer: str = "adam"
    weight_decay: float = 0.0

    # Learning rate scheduler
    scheduler: str = "cyclic"  # Options: cyclic, plateau, cosine, none
    scheduler_patience: int = 10
    scheduler_factor: float = 0.5
    scheduler_step_size: int = 50

    # Gradient clipping
    grad_clip: float = 1.0

    # Loss weights (learnable or fixed)
    learnable_loss_weights: bool = True
    data_loss_weight: float = 1.0
    physics_loss_weight: float = 1.0
    boundary_loss_weight: float = 1.0
    reg_loss_weight: float = 0.1

    # Loss scheduling
    loss_schedule: str = "linear"  # Options: linear, exponential, none
    alpha_start: float = 0.8
    alpha_end: float = 0.2

    # Logging
    log_interval: int = 50
    save_interval: int = 100

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class DataConfig:
    """Data configuration."""

    # Grid size
    nx: int = 32
    ny: int = 16
    nt: int = 8

    # Domain
    x_min: float = 0.0
    x_max: float = 1.0
    y_min: float = -0.5
    y_max: float = 0.5
    t_min: float = 0.0
    t_max: float = 1.0

    # Problem type
    problem_type: str = "poiseuille"  # Options: poiseuille, cavity, custom
    reynolds_number: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class OptimizationConfig:
    """Hyperparameter optimization configuration."""

    # Optuna settings
    n_trials: int = 20
    study_name: str = "flow_hypertune"
    direction: str = "minimize"

    # Search space
    pinn_hidden_min: int = 16
    pinn_hidden_max: int = 64
    pinn_n_layers: int = 2

    fno_width_min: int = 4
    fno_width_max: int = 16
    fno_modes1_min: int = 2
    fno_modes1_max: int = 8
    fno_modes2_min: int = 2
    fno_modes2_max: int = 4

    fno_weight_min: float = 0.05
    fno_weight_max: float = 0.5

    lr_min: float = 1e-4
    lr_max: float = 1e-2

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class PathConfig:
    """Path configuration."""

    # Directories
    checkpoint_dir: Path = field(default_factory=lambda: CHECKPOINTS_DIR)
    results_dir: Path = field(default_factory=lambda: RESULTS_DIR)

    # Files
    model_name: str = "navier_stokes_model.pt"
    config_file: Optional[str] = None
    resume_from: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        data = asdict(self)
        # Convert Path objects to strings
        data['checkpoint_dir'] = str(data['checkpoint_dir'])
        data['results_dir'] = str(data['results_dir'])
        return data


@dataclass
class ExperimentConfig:
    """Complete experiment configuration."""

    # Sub-configurations
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)
    paths: PathConfig = field(default_factory=PathConfig)

    # Experiment settings
    experiment_name: str = "navier_stokes_experiment"
    seed: int = 42
    device: str = str(device)
    use_cuda: bool = True
    num_workers: int = 0

    # Mode
    mode: str = "train"  # Options: train, eval, tune
    skip_optimization: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'model': self.model.to_dict(),
            'training': self.training.to_dict(),
            'data': self.data.to_dict(),
            'optimization': self.optimization.to_dict(),
            'paths': self.paths.to_dict(),
            'experiment_name': self.experiment_name,
            'seed': self.seed,
            'device': self.device,
            'use_cuda': self.use_cuda,
            'num_workers': self.num_workers,
            'mode': self.mode,
            'skip_optimization': self.skip_optimization
        }

    def save(self, filepath: str):
        """Save configuration to JSON file."""
        filepath = Path(filepath)
        filepath.parent.mkdir(exist_ok=True, parents=True)

        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=4)

    @classmethod
    def load(cls, filepath: str) -> 'ExperimentConfig':
        """Load configuration from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)

        return cls(
            model=ModelConfig(**data.get('model', {})),
            training=TrainingConfig(**data.get('training', {})),
            data=DataConfig(**data.get('data', {})),
            optimization=OptimizationConfig(**data.get('optimization', {})),
            paths=PathConfig(**{k: v for k, v in data.get('paths', {}).items()
                              if k not in ['checkpoint_dir', 'results_dir']}),
            experiment_name=data.get('experiment_name', 'navier_stokes_experiment'),
            seed=data.get('seed', 42),
            device=data.get('device', str(device)),
            use_cuda=data.get('use_cuda', True),
            num_workers=data.get('num_workers', 0),
            mode=data.get('mode', 'train'),
            skip_optimization=data.get('skip_optimization', False)
        )


def create_argument_parser() -> argparse.ArgumentParser:
    """
    Create argument parser for command-line configuration.

    Returns:
        Configured argument parser
    """
    parser = argparse.ArgumentParser(
        description='Navier-Stokes Hybrid PINN-FNO Solver',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # General arguments
    general = parser.add_argument_group('General')
    general.add_argument('--config', type=str, default=None,
                        help='Path to configuration JSON file')
    general.add_argument('--mode', type=str, default='train',
                        choices=['train', 'eval', 'tune'],
                        help='Execution mode')
    general.add_argument('--experiment-name', type=str, default='navier_stokes_experiment',
                        help='Name of the experiment')
    general.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    general.add_argument('--device', type=str, default=None,
                        help='Device to use (cuda:0, cpu, etc.)')

    # Model arguments
    model = parser.add_argument_group('Model Architecture')
    model.add_argument('--pinn-layers', type=int, nargs='+', default=[3, 32, 32, 3],
                      help='PINN layer sizes')
    model.add_argument('--fno-width', type=int, default=8,
                      help='FNO width parameter')
    model.add_argument('--fno-modes1', type=int, default=2,
                      help='FNO modes in first dimension')
    model.add_argument('--fno-modes2', type=int, default=2,
                      help='FNO modes in second dimension')
    model.add_argument('--fno-weight', type=float, default=0.1,
                      help='Weight for FNO component in hybrid model')

    # Training arguments
    training = parser.add_argument_group('Training Configuration')
    training.add_argument('--epochs', type=int, default=500,
                         help='Number of training epochs')
    training.add_argument('--lr', '--learning-rate', type=float, default=1e-3,
                         dest='learning_rate', help='Learning rate')
    training.add_argument('--optimizer', type=str, default='adam',
                         choices=['adam', 'sgd', 'adamw'],
                         help='Optimizer type')
    training.add_argument('--weight-decay', type=float, default=0.0,
                         help='Weight decay (L2 regularization)')
    training.add_argument('--scheduler', type=str, default='cyclic',
                         choices=['cyclic', 'plateau', 'cosine', 'none'],
                         help='Learning rate scheduler')
    training.add_argument('--grad-clip', type=float, default=1.0,
                         help='Gradient clipping max norm')
    training.add_argument('--log-interval', type=int, default=50,
                         help='Logging interval (epochs)')

    # Data arguments
    data = parser.add_argument_group('Data Configuration')
    data.add_argument('--nx', type=int, default=32,
                     help='Grid points in x direction')
    data.add_argument('--ny', type=int, default=16,
                     help='Grid points in y direction')
    data.add_argument('--nt', type=int, default=8,
                     help='Number of time steps')
    data.add_argument('--problem-type', type=str, default='poiseuille',
                     choices=['poiseuille', 'cavity', 'custom'],
                     help='Type of flow problem')
    data.add_argument('--reynolds', type=float, default=1.0,
                     help='Reynolds number')

    # Optimization arguments
    optimization = parser.add_argument_group('Hyperparameter Optimization')
    optimization.add_argument('--n-trials', type=int, default=20,
                            help='Number of Optuna trials')
    optimization.add_argument('--skip-optimization', action='store_true',
                            help='Skip hyperparameter optimization')

    # Path arguments
    paths = parser.add_argument_group('Paths')
    paths.add_argument('--checkpoint-dir', type=str, default=str(CHECKPOINTS_DIR),
                      help='Directory to save checkpoints')
    paths.add_argument('--results-dir', type=str, default=str(RESULTS_DIR),
                      help='Directory to save results')
    paths.add_argument('--model-name', type=str, default='navier_stokes_model.pt',
                      help='Model filename')
    paths.add_argument('--resume-from', type=str, default=None,
                      help='Path to checkpoint to resume from')
    paths.add_argument('--save-config', type=str, default=None,
                      help='Save current configuration to file and exit')

    return parser


def parse_arguments(args=None) -> ExperimentConfig:
    """
    Parse command-line arguments and create experiment configuration.

    Args:
        args: Optional list of arguments (for testing)

    Returns:
        ExperimentConfig object
    """
    parser = create_argument_parser()
    parsed_args = parser.parse_args(args)

    # If config file is provided, load from file first
    if parsed_args.config:
        config = ExperimentConfig.load(parsed_args.config)
    else:
        config = ExperimentConfig()

    # Override with command-line arguments
    # Model configuration
    if hasattr(parsed_args, 'pinn_layers'):
        config.model.pinn_layers = parsed_args.pinn_layers
    if hasattr(parsed_args, 'fno_width'):
        config.model.fno_width = parsed_args.fno_width
    if hasattr(parsed_args, 'fno_modes1'):
        config.model.fno_modes1 = parsed_args.fno_modes1
    if hasattr(parsed_args, 'fno_modes2'):
        config.model.fno_modes2 = parsed_args.fno_modes2
    if hasattr(parsed_args, 'fno_weight'):
        config.model.fno_weight = parsed_args.fno_weight

    # Training configuration
    if hasattr(parsed_args, 'epochs'):
        config.training.epochs = parsed_args.epochs
    if hasattr(parsed_args, 'learning_rate'):
        config.training.learning_rate = parsed_args.learning_rate
    if hasattr(parsed_args, 'optimizer'):
        config.training.optimizer = parsed_args.optimizer
    if hasattr(parsed_args, 'weight_decay'):
        config.training.weight_decay = parsed_args.weight_decay
    if hasattr(parsed_args, 'scheduler'):
        config.training.scheduler = parsed_args.scheduler
    if hasattr(parsed_args, 'grad_clip'):
        config.training.grad_clip = parsed_args.grad_clip
    if hasattr(parsed_args, 'log_interval'):
        config.training.log_interval = parsed_args.log_interval

    # Data configuration
    if hasattr(parsed_args, 'nx'):
        config.data.nx = parsed_args.nx
    if hasattr(parsed_args, 'ny'):
        config.data.ny = parsed_args.ny
    if hasattr(parsed_args, 'nt'):
        config.data.nt = parsed_args.nt
    if hasattr(parsed_args, 'problem_type'):
        config.data.problem_type = parsed_args.problem_type
    if hasattr(parsed_args, 'reynolds'):
        config.data.reynolds_number = parsed_args.reynolds

    # Optimization configuration
    if hasattr(parsed_args, 'n_trials'):
        config.optimization.n_trials = parsed_args.n_trials
    if hasattr(parsed_args, 'skip_optimization'):
        config.skip_optimization = parsed_args.skip_optimization

    # Path configuration
    if hasattr(parsed_args, 'checkpoint_dir'):
        config.paths.checkpoint_dir = Path(parsed_args.checkpoint_dir)
    if hasattr(parsed_args, 'results_dir'):
        config.paths.results_dir = Path(parsed_args.results_dir)
    if hasattr(parsed_args, 'model_name'):
        config.paths.model_name = parsed_args.model_name
    if hasattr(parsed_args, 'resume_from'):
        config.paths.resume_from = parsed_args.resume_from

    # General configuration
    if hasattr(parsed_args, 'experiment_name'):
        config.experiment_name = parsed_args.experiment_name
    if hasattr(parsed_args, 'seed'):
        config.seed = parsed_args.seed
    if hasattr(parsed_args, 'device') and parsed_args.device:
        config.device = parsed_args.device
    if hasattr(parsed_args, 'mode'):
        config.mode = parsed_args.mode

    # Save config if requested
    if hasattr(parsed_args, 'save_config') and parsed_args.save_config:
        config.save(parsed_args.save_config)
        print(f"Configuration saved to {parsed_args.save_config}")
        exit(0)

    return config


def get_default_config() -> ExperimentConfig:
    """
    Get default experiment configuration.

    Returns:
        Default ExperimentConfig
    """
    return ExperimentConfig()


def print_config(config: ExperimentConfig):
    """
    Print configuration in a formatted way.

    Args:
        config: ExperimentConfig to print
    """
    print("=" * 80)
    print("EXPERIMENT CONFIGURATION")
    print("=" * 80)

    print(f"\nExperiment: {config.experiment_name}")
    print(f"Mode: {config.mode}")
    print(f"Device: {config.device}")
    print(f"Seed: {config.seed}")

    print("\nModel Architecture:")
    print(f"  PINN Layers: {config.model.pinn_layers}")
    print(f"  FNO Width: {config.model.fno_width}")
    print(f"  FNO Modes: ({config.model.fno_modes1}, {config.model.fno_modes2})")
    print(f"  FNO Weight: {config.model.fno_weight}")

    print("\nTraining Configuration:")
    print(f"  Epochs: {config.training.epochs}")
    print(f"  Learning Rate: {config.training.learning_rate}")
    print(f"  Optimizer: {config.training.optimizer}")
    print(f"  Scheduler: {config.training.scheduler}")
    print(f"  Gradient Clipping: {config.training.grad_clip}")

    print("\nData Configuration:")
    print(f"  Grid Size: ({config.data.nx}, {config.data.ny}, {config.data.nt})")
    print(f"  Problem Type: {config.data.problem_type}")
    print(f"  Reynolds Number: {config.data.reynolds_number}")

    if not config.skip_optimization:
        print("\nOptimization Configuration:")
        print(f"  Trials: {config.optimization.n_trials}")
        print(f"  Study Name: {config.optimization.study_name}")

    print("\nPaths:")
    print(f"  Checkpoints: {config.paths.checkpoint_dir}")
    print(f"  Results: {config.paths.results_dir}")
    print(f"  Model Name: {config.paths.model_name}")

    print("=" * 80)


# Example usage and presets
def get_quick_test_config() -> ExperimentConfig:
    """Get configuration for quick testing (fewer epochs)."""
    config = ExperimentConfig()
    config.training.epochs = 100
    config.optimization.n_trials = 5
    config.data.nx = 16
    config.data.ny = 8
    config.experiment_name = "quick_test"
    return config


def get_full_training_config() -> ExperimentConfig:
    """Get configuration for full training."""
    config = ExperimentConfig()
    config.training.epochs = 1000
    config.optimization.n_trials = 50
    config.data.nx = 64
    config.data.ny = 32
    config.experiment_name = "full_training"
    return config


def get_evaluation_config(model_path: str) -> ExperimentConfig:
    """Get configuration for evaluation only."""
    config = ExperimentConfig()
    config.mode = "eval"
    config.skip_optimization = True
    config.paths.resume_from = model_path
    config.experiment_name = "evaluation"
    return config
