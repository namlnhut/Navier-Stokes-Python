# Usage Guide: Arguments and Configuration

This guide explains how to use the comprehensive argument system for configuring and running the Navier-Stokes solver.

## Quick Start

### 1. Run with Default Settings

```bash
python main.py
```

### 2. Run with Configuration File

```bash
python main.py --config configs/default_config.json
```

### 3. Run Quick Test (Fast Training)

```bash
python main.py --config configs/quick_test.json
```

### 4. Run High-Resolution Training

```bash
python main.py --config configs/high_res.json
```

## Command-Line Arguments

The solver supports comprehensive command-line arguments organized into groups:

### General Arguments

```bash
python main.py \
    --mode train \                      # Mode: train, eval, or tune
    --experiment-name my_experiment \   # Name of experiment
    --seed 42 \                         # Random seed
    --device cuda:0                     # Device (cuda:0, cpu, etc.)
```

### Model Architecture

```bash
python main.py \
    --pinn-layers 3 48 48 3 \          # PINN layer sizes
    --fno-width 12 \                    # FNO width parameter
    --fno-modes1 6 \                    # FNO modes in dimension 1
    --fno-modes2 3 \                    # FNO modes in dimension 2
    --fno-weight 0.15                   # Weight for FNO component
```

### Training Configuration

```bash
python main.py \
    --epochs 500 \                      # Number of training epochs
    --lr 0.001 \                        # Learning rate
    --optimizer adam \                  # Optimizer (adam, sgd, adamw)
    --scheduler cyclic \                # LR scheduler (cyclic, plateau, cosine, none)
    --grad-clip 1.0 \                   # Gradient clipping max norm
    --log-interval 50                   # Logging interval
```

### Data Configuration

```bash
python main.py \
    --nx 32 \                           # Grid points in x
    --ny 16 \                           # Grid points in y
    --nt 8 \                            # Time steps
    --problem-type poiseuille \         # Problem type
    --reynolds 1.0                      # Reynolds number
```

### Hyperparameter Optimization

```bash
python main.py \
    --n-trials 20 \                     # Number of Optuna trials
    --skip-optimization                 # Skip hyperparameter tuning
```

### Paths

```bash
python main.py \
    --checkpoint-dir ./checkpoints \    # Checkpoint directory
    --results-dir ./results \           # Results directory
    --model-name my_model.pt \          # Model filename
    --resume-from checkpoints/model.pt  # Resume from checkpoint
```

## Configuration Files

### Structure

Configuration files are JSON files with the following structure:

```json
{
    "model": {
        "pinn_layers": [3, 32, 32, 3],
        "fno_width": 8,
        "fno_modes1": 2,
        "fno_modes2": 2,
        "fno_weight": 0.1
    },
    "training": {
        "epochs": 500,
        "learning_rate": 0.001,
        "optimizer": "adam",
        "scheduler": "cyclic"
    },
    "data": {
        "nx": 32,
        "ny": 16,
        "nt": 8,
        "problem_type": "poiseuille"
    },
    "optimization": {
        "n_trials": 20,
        "study_name": "flow_hypertune"
    },
    "experiment_name": "my_experiment",
    "seed": 42,
    "mode": "train"
}
```

### Saving Configuration

Save your current settings to a configuration file:

```bash
python main.py --save-config configs/my_config.json
```

This creates a JSON file with all current settings and exits without training.

### Loading Configuration

Load configuration from file (command-line args override file settings):

```bash
python main.py --config configs/my_config.json --epochs 1000
```

## Common Use Cases

### 1. Quick Test Run (5 minutes)

```bash
python main.py --config configs/quick_test.json
```

Settings:
- 100 epochs
- Small grid (16x8)
- 5 optimization trials
- Fast for testing changes

### 2. Standard Training (30-60 minutes)

```bash
python main.py --config configs/default_config.json
```

Settings:
- 500 epochs
- Standard grid (32x16)
- 20 optimization trials
- Good balance of speed and accuracy

### 3. High-Resolution Training (2-4 hours)

```bash
python main.py --config configs/high_res.json
```

Settings:
- 1000 epochs
- Large grid (64x32)
- 50 optimization trials
- Best accuracy

### 4. Evaluation Only

```bash
python main.py \
    --mode eval \
    --skip-optimization \
    --resume-from checkpoints/navier_stokes_model.pt
```

### 5. Custom Hyperparameters

```bash
python main.py \
    --epochs 750 \
    --lr 0.0005 \
    --pinn-layers 3 64 64 64 3 \
    --fno-width 16 \
    --nx 48 --ny 24
```

### 6. Skip Optimization (Use Default Model)

```bash
python main.py --skip-optimization --epochs 500
```

Trains directly with default hyperparameters, skipping Optuna optimization.

## Python API Usage

### Import and Use in Code

```python
from utils import parse_arguments, print_config

# Parse command-line arguments
config = parse_arguments()

# Print configuration
print_config(config)

# Access configuration
print(f"Epochs: {config.training.epochs}")
print(f"Learning Rate: {config.training.learning_rate}")
print(f"Grid Size: {config.data.nx}x{config.data.ny}")
```

### Use Preset Configurations

```python
from utils import get_quick_test_config, get_full_training_config

# Quick test
config = get_quick_test_config()

# Full training
config = get_full_training_config()

# Custom
from utils import ExperimentConfig
config = ExperimentConfig()
config.training.epochs = 750
config.model.fno_width = 16
```

### Save/Load Configuration

```python
from utils import ExperimentConfig

# Create configuration
config = ExperimentConfig()
config.training.epochs = 1000
config.data.nx = 64

# Save to file
config.save("configs/my_custom_config.json")

# Load from file
config = ExperimentConfig.load("configs/my_custom_config.json")
```

## Configuration Reference

### ModelConfig

- `pinn_layers`: List of integers, PINN layer sizes
- `pinn_activation`: String, activation function (tanh, relu, etc.)
- `fno_width`: Integer, FNO width parameter
- `fno_modes1`: Integer, FNO modes in first dimension
- `fno_modes2`: Integer, FNO modes in second dimension
- `fno_weight`: Float, weight for FNO component (0.0-1.0)

### TrainingConfig

- `epochs`: Integer, number of training epochs
- `learning_rate`: Float, initial learning rate
- `optimizer`: String, optimizer type (adam, sgd, adamw)
- `weight_decay`: Float, L2 regularization weight
- `scheduler`: String, LR scheduler (cyclic, plateau, cosine, none)
- `grad_clip`: Float, gradient clipping max norm
- `log_interval`: Integer, epochs between logging

### DataConfig

- `nx`, `ny`, `nt`: Integers, grid dimensions
- `x_min`, `x_max`: Float, x domain bounds
- `y_min`, `y_max`: Float, y domain bounds
- `t_min`, `t_max`: Float, time domain bounds
- `problem_type`: String, problem type (poiseuille, cavity, custom)
- `reynolds_number`: Float, Reynolds number

### OptimizationConfig

- `n_trials`: Integer, number of Optuna trials
- `study_name`: String, name of Optuna study
- `direction`: String, optimization direction (minimize, maximize)
- Search space bounds for various hyperparameters

## Tips and Best Practices

1. **Start Small**: Use `quick_test.json` to verify your setup works
2. **Iterate**: Adjust hyperparameters based on results
3. **Save Configs**: Save successful configurations for reproducibility
4. **Use Seeds**: Set `--seed` for reproducible results
5. **Monitor GPU**: Watch GPU memory usage with high-resolution configs
6. **Gradual Increase**: Increase grid size gradually (16→32→64)
7. **Log Everything**: Use reasonable `--log-interval` values

## Troubleshooting

### Out of Memory

Reduce:
- `--nx`, `--ny`, `--nt`: Grid size
- `--fno-width`: FNO width
- `--pinn-layers`: Fewer/smaller PINN layers

### Slow Convergence

Try:
- Increase `--lr`: Learning rate
- Change `--scheduler`: Try different schedulers
- Increase `--epochs`: More training time
- Adjust `--fno-weight`: Balance between PINN/FNO

### Poor Accuracy

Try:
- Increase grid resolution (`--nx`, `--ny`)
- Larger model (`--fno-width`, `--pinn-layers`)
- More optimization trials (`--n-trials`)
- Longer training (`--epochs`)

## Help

View all available options:

```bash
python main.py --help
```

View specific group help:

```bash
python main.py --help | grep -A 20 "Model Architecture"
```
