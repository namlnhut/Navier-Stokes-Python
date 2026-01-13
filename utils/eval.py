"""
Model evaluation and visualization utilities.
"""

import torch
import numpy as np
import pandas as pd

from config.config import device, DEFAULT_PLOTS_PATH, logger
from models.hybrid import RobustHybridModel
from utils.data_utils import create_poiseuille_data
from utils.visualization import plot_flow_field_comparison


def infer_and_evaluate(model_path: str, nx: int = 32, ny: int = 16):
    """
    Perform inference and evaluation on the trained model.

    Args:
        model_path: Path to model weights.
        nx, ny: Grid sizes.

    Returns:
        Predicted flow, true flow, evaluation DataFrame.
    """
    checkpoint = torch.load(model_path)
    hyperparams = checkpoint['hyperparams']
    model = RobustHybridModel(
        pinn_layers=hyperparams['pinn_layers'],
        modes1=hyperparams['modes1'],
        modes2=hyperparams['modes2'],
        width=hyperparams['width'],
        fno_weight=hyperparams['fno_weight']
    ).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()

    coords_data, true_flow_data = create_poiseuille_data(nx, ny, 1)
    coords = torch.tensor(coords_data[:, :, 0, :], dtype=torch.float32).unsqueeze(0).to(device)
    true_flow = torch.tensor(true_flow_data[:, :, 0, :], dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        pred_flow = model(coords)

    pred_flow = pred_flow.cpu().numpy().squeeze()
    true_flow = true_flow.cpu().numpy().squeeze()

    x = np.linspace(0, 1, nx)
    y = np.linspace(-0.5, 0.5, ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    u_pred, v_pred = pred_flow[:, :, 0], pred_flow[:, :, 1]
    u_true, v_true = true_flow[:, :, 0], true_flow[:, :, 1]

    # Metrics
    mae_all = np.mean(np.abs(pred_flow - true_flow))
    mse_all = np.mean((pred_flow - true_flow)**2)
    corr_all = np.corrcoef(pred_flow.flatten(), true_flow.flatten())[0, 1]
    mae_u = np.mean(np.abs(u_pred - u_true))
    corr_u = np.corrcoef(u_pred.flatten(), u_true.flatten())[0, 1]

    eval_data = {
        'Metric': ['MAE (all)', 'MSE (all)', 'Correlation (all)', 'MAE (u)', 'Correlation (u)'],
        'Value': [f"{mae_all:.4e}", f"{mse_all:.4e}", f"{corr_all:.4f}", f"{mae_u:.4e}", f"{corr_u:.4f}"]
    }
    eval_df = pd.DataFrame(eval_data)

    # Generate comprehensive visualization
    logger.info("Generating flow field visualization...")
    coords_mesh = (X, Y)
    plot_flow_field_comparison(pred_flow, true_flow, coords_mesh, save_path=DEFAULT_PLOTS_PATH)

    logger.info(f"Evaluation complete. Metrics:\n{eval_df.to_string(index=False)}")

    return pred_flow, true_flow, eval_df