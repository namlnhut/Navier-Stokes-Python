"""
Hyperparameter tuning utilities using Optuna.
"""

from utils.train_utils import train_model


def objective(trial):
    """
    Optuna objective function for hyperparameter tuning.

    Args:
        trial: Optuna trial object.

    Returns:
        Objective value to minimize.
    """
    hyperparams = {
        'pinn_layers': [3] + [trial.suggest_int(f'hidden_{i}', 16, 64) for i in range(2)] + [3],
        'modes1': trial.suggest_int('modes1', 2, 8),
        'modes2': trial.suggest_int('modes2', 2, 4),
        'width': trial.suggest_int('width', 4, 16),
        'fno_weight': trial.suggest_float('fno_weight', 0.05, 0.5),
        'lr': trial.suggest_float('lr', 1e-4, 1e-2, log=True),
        'epochs': 500
    }

    objective_value, _, _ = train_model(hyperparams)
    return objective_value