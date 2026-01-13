"""
Data generation utilities for Navier-Stokes solver.
"""

import numpy as np


def create_poiseuille_data(nx: int, ny: int, nt: int):
    """
    Generate Poiseuille flow data for training and testing.

    Args:
        nx: Grid points in x.
        ny: Grid points in y.
        nt: Time steps.

    Returns:
        coords: Coordinates tensor (nx, ny, nt, 3).
        flow: Velocity and pressure (nx, ny, nt, 3).
    """
    x = np.linspace(0, 1, nx)
    y = np.linspace(-0.5, 0.5, ny)
    t = np.linspace(0, 1, nt)

    X, Y, T = np.meshgrid(x, y, t, indexing='ij')

    # Poiseuille: u = 1 - 4*y^2, v=0, p = -x (unit gradient)
    U = 1 - 4 * Y**2
    V = np.zeros_like(U)
    P = -X

    coords = np.stack([X, Y, T], axis=-1)
    flow = np.stack([U, V, P], axis=-1)

    return coords, flow
