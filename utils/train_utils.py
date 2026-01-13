"""
Training utilities for Navier-Stokes solver.
"""

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CyclicLR
from typing import Dict

from config.config import device, logger
from models.hybrid import RobustHybridModel
from utils.data_utils import create_poiseuille_data
from utils.loss import compute_total_loss


def train_model(hyperparams: Dict):
    """
    Train the hybrid model with given hyperparameters.

    Args:
        hyperparams: Dictionary of hyperparameters.

    Returns:
        Objective value, history, trained model.
    """
    nx, ny, nt = 32, 16, 8
    coords, true_flow = create_poiseuille_data(nx, ny, nt)
    coords = torch.tensor(coords[:, :, 0, :], dtype=torch.float32).unsqueeze(0).to(device)  # Steady-state
    true_flow = torch.tensor(true_flow[:, :, 0, :], dtype=torch.float32).unsqueeze(0).to(device)

    model = RobustHybridModel(
        pinn_layers=hyperparams['pinn_layers'],
        modes1=hyperparams['modes1'],
        modes2=hyperparams['modes2'],
        width=hyperparams['width'],
        fno_weight=hyperparams['fno_weight']
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=hyperparams['lr'])
    scheduler = CyclicLR(optimizer, base_lr=hyperparams['lr']/10, max_lr=hyperparams['lr'], step_size_up=50, mode='triangular2')

    epochs = hyperparams['epochs']
    history = {'total_loss': [], 'data_loss': [], 'physics_loss': [], 'boundary_loss': [], 'accuracy': []}

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        alpha = 0.8 * (1 - epoch / epochs) + 0.2 * (epoch / epochs)  # Schedule: start high data, end high physics

        total_loss, losses = compute_total_loss(model, coords, true_flow, model.log_weights, alpha)
        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Gradient clipping
        optimizer.step()
        scheduler.step()

        # Accuracy (simple threshold-based for flow >0.5 as 'correct')
        with torch.no_grad():
            pred = model(coords)
            acc = (torch.abs(pred - true_flow) < 0.05).float().mean().item()

        losses = [l.item() for l in losses]
        history['total_loss'].append(total_loss.item())
        history['data_loss'].append(losses[0])
        history['physics_loss'].append(losses[1])
        history['boundary_loss'].append(losses[2])
        history['accuracy'].append(acc)

        if epoch % 50 == 0:
            logger.info(f"Epoch {epoch}: Loss={total_loss.item():.4e}, Acc={acc:.4f}")

    # Objective: Balanced for sweet spot - equal weight initially, harsher on physics if needed
    final_data_loss = history['data_loss'][-1]
    final_physics_loss = history['physics_loss'][-1]
    objective = final_data_loss + 2 * final_physics_loss  # Adjusted for balance

    return objective, history, model