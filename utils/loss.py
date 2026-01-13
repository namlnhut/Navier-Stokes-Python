"""
Loss computation functions for physics-informed training.
"""

import torch
import torch.nn.functional as F


def compute_physics_loss(model, coords):
    """
    Compute physics loss (continuity and momentum residuals).

    Args:
        model: Trained model.
        coords: Coordinate tensor.

    Returns:
        Physics loss value.
    """
    coords.requires_grad_(True)
    pred = model(coords)
    u, v, p = pred[..., 0], pred[..., 1], pred[..., 2]

    # Continuity: du/dx + dv/dy = 0
    du_dx = torch.autograd.grad(u.sum(), coords, create_graph=True)[0][..., 0]
    dv_dy = torch.autograd.grad(v.sum(), coords, create_graph=True)[0][..., 1]
    continuity = (du_dx + dv_dy)**2

    # Momentum (simplified, steady-state, Re=1)
    du_dy = torch.autograd.grad(u.sum(), coords, create_graph=True)[0][..., 1]
    d2u_dy2 = torch.autograd.grad(du_dy.sum(), coords, create_graph=True)[0][..., 1]
    dp_dx = torch.autograd.grad(p.sum(), coords, create_graph=True)[0][..., 0]
    momentum_x = (d2u_dy2 + dp_dx)**2  # Simplified NS: nu*d2u/dy2 = dp/dx, nu=1

    physics_loss = torch.mean(continuity + momentum_x)
    return physics_loss


def compute_boundary_loss(model, coords):
    """
    Compute boundary loss for no-slip conditions.

    Args:
        model: Trained model.
        coords: Coordinate tensor.

    Returns:
        Boundary loss value.
    """
    # Boundaries at y = ±0.5
    mask_top = torch.abs(coords[..., 1] - 0.5) < 1e-3
    mask_bottom = torch.abs(coords[..., 1] + 0.5) < 1e-3
    mask = mask_top | mask_bottom

    pred = model(coords)
    u, v = pred[..., 0], pred[..., 1]
    boundary_u = torch.mean((u[mask])**2)
    boundary_v = torch.mean((v[mask])**2)

    return boundary_u + boundary_v


def compute_total_loss(model, coords, true_flow, log_weights, alpha):
    """
    Compute total multi-component loss.

    Args:
        model: Trained model.
        coords: Coordinate tensor.
        true_flow: True flow data.
        log_weights: Learnable log weights.
        alpha: Scheduling factor for balancing data and physics.

    Returns:
        Total loss, individual components.
    """
    weights = torch.exp(log_weights)

    # Data loss
    pred = model(coords)
    data_loss = F.mse_loss(pred, true_flow)

    # Physics loss
    physics_loss = compute_physics_loss(model, coords)

    # Boundary loss
    boundary_loss = compute_boundary_loss(model, coords)

    # Regularization (L2 on weights)
    reg_loss = sum(p.pow(2.0).sum() for p in model.parameters()) / len(list(model.parameters()))

    # Merged with schedule: high data early, high physics late
    total_loss = weights[0] * data_loss * alpha + \
                 weights[1] * physics_loss * (1 - alpha) + \
                 weights[2] * boundary_loss * (1 - alpha) + \
                 weights[3] * reg_loss

    return total_loss, (data_loss, physics_loss, boundary_loss, reg_loss)
