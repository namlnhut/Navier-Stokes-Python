"""
Visualization utilities for flow fields, training metrics, and comparisons.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.mplot3d import Axes3D
from typing import Dict, List, Optional, Tuple
from pathlib import Path

from config.config import RESULTS_DIR, logger


def create_custom_colormap(name: str = 'flow'):
    """
    Create custom colormap for flow visualization.

    Args:
        name: Type of colormap ('flow', 'divergence', 'error')

    Returns:
        Matplotlib colormap
    """
    if name == 'flow':
        colors = ['#0d47a1', '#1976d2', '#42a5f5', '#90caf9', '#e3f2fd',
                  '#fff9c4', '#ffee58', '#ffc107', '#ff6f00', '#e65100']
    elif name == 'divergence':
        colors = ['#006400', '#90ee90', '#ffffff', '#ff6b6b', '#8b0000']
    elif name == 'error':
        colors = ['#ffffff', '#ffe0e0', '#ffb3b3', '#ff8080', '#ff0000']
    else:
        return plt.cm.viridis

    return LinearSegmentedColormap.from_list(name, colors, N=256)


def plot_training_history(history: Dict[str, List[float]],
                          save_path: Optional[str] = None,
                          title: str = "Training History",
                          figsize: Tuple[int, int] = (16, 10)) -> plt.Figure:
    """
    Plot comprehensive training history with multiple metrics.

    Args:
        history: Dictionary of metric_name -> list of values
        save_path: Path to save the figure
        title: Title of the plot
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    fig.suptitle(title, fontsize=16, fontweight='bold')

    epochs = range(len(history.get('total_loss', [])))

    # Plot 1: Total Loss
    if 'total_loss' in history:
        axes[0, 0].plot(epochs, history['total_loss'], 'b-', linewidth=2, label='Total Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Total Loss')
        axes[0, 0].set_yscale('log')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend()

    # Plot 2: Loss Components
    loss_components = ['data_loss', 'physics_loss', 'boundary_loss']
    available_losses = [loss for loss in loss_components if loss in history]
    if available_losses:
        for loss_name in available_losses:
            axes[0, 1].plot(epochs, history[loss_name], linewidth=2,
                           label=loss_name.replace('_', ' ').title())
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].set_title('Loss Components')
        axes[0, 1].set_yscale('log')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

    # Plot 3: Accuracy
    if 'accuracy' in history:
        axes[0, 2].plot(epochs, history['accuracy'], 'g-', linewidth=2)
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].set_ylabel('Accuracy')
        axes[0, 2].set_title('Model Accuracy')
        axes[0, 2].grid(True, alpha=0.3)
        axes[0, 2].set_ylim([0, 1.05])

    # Plot 4: Data Loss vs Physics Loss
    if 'data_loss' in history and 'physics_loss' in history:
        axes[1, 0].scatter(history['data_loss'], history['physics_loss'],
                          c=epochs, cmap='viridis', alpha=0.6, s=30)
        axes[1, 0].set_xlabel('Data Loss')
        axes[1, 0].set_ylabel('Physics Loss')
        axes[1, 0].set_title('Data Loss vs Physics Loss')
        axes[1, 0].set_xscale('log')
        axes[1, 0].set_yscale('log')
        axes[1, 0].grid(True, alpha=0.3)
        cbar = plt.colorbar(axes[1, 0].collections[0], ax=axes[1, 0])
        cbar.set_label('Epoch')

    # Plot 5: Accuracy vs Data Loss
    if 'accuracy' in history and 'data_loss' in history:
        axes[1, 1].scatter(history['data_loss'], history['accuracy'],
                          c=epochs, cmap='plasma', alpha=0.6, s=30)
        axes[1, 1].set_xlabel('Data Loss')
        axes[1, 1].set_ylabel('Accuracy')
        axes[1, 1].set_title('Accuracy vs Data Loss')
        axes[1, 1].set_xscale('log')
        axes[1, 1].grid(True, alpha=0.3)
        cbar = plt.colorbar(axes[1, 1].collections[0], ax=axes[1, 1])
        cbar.set_label('Epoch')

    # Plot 6: Loss Ratio (Physics/Data)
    if 'data_loss' in history and 'physics_loss' in history:
        loss_ratio = [p/d if d > 0 else 0 for p, d in zip(history['physics_loss'], history['data_loss'])]
        axes[1, 2].plot(epochs, loss_ratio, 'r-', linewidth=2)
        axes[1, 2].set_xlabel('Epoch')
        axes[1, 2].set_ylabel('Ratio')
        axes[1, 2].set_title('Physics Loss / Data Loss Ratio')
        axes[1, 2].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(exist_ok=True, parents=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Training history plot saved to {save_path}")

    return fig


def plot_flow_field_comparison(pred_flow: np.ndarray,
                               true_flow: np.ndarray,
                               coords: Optional[np.ndarray] = None,
                               save_path: Optional[str] = None,
                               title: str = "Flow Field Comparison",
                               figsize: Tuple[int, int] = (20, 14)) -> plt.Figure:
    """
    Plot comprehensive comparison of predicted and true flow fields.

    Args:
        pred_flow: Predicted flow (nx, ny, 3) [u, v, p]
        true_flow: True flow (nx, ny, 3) [u, v, p]
        coords: Coordinate meshgrid (optional)
        save_path: Path to save the figure
        title: Title of the plot
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    nx, ny = pred_flow.shape[:2]

    if coords is None:
        x = np.linspace(0, 1, nx)
        y = np.linspace(-0.5, 0.5, ny)
        X, Y = np.meshgrid(x, y, indexing='ij')
    else:
        X, Y = coords

    u_pred, v_pred, p_pred = pred_flow[:, :, 0], pred_flow[:, :, 1], pred_flow[:, :, 2]
    u_true, v_true, p_true = true_flow[:, :, 0], true_flow[:, :, 1], true_flow[:, :, 2]

    fig = plt.figure(figsize=figsize)
    fig.suptitle(title, fontsize=18, fontweight='bold')

    # Row 1: u-velocity
    # Predicted
    ax1 = fig.add_subplot(3, 4, 1, projection='3d')
    surf1 = ax1.plot_surface(X, Y, u_pred, cmap='viridis', alpha=0.9)
    ax1.set_title('Predicted u-velocity', fontweight='bold')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.set_zlabel('u')
    fig.colorbar(surf1, ax=ax1, shrink=0.5)

    # True
    ax2 = fig.add_subplot(3, 4, 2, projection='3d')
    surf2 = ax2.plot_surface(X, Y, u_true, cmap='viridis', alpha=0.9)
    ax2.set_title('True u-velocity', fontweight='bold')
    ax2.set_xlabel('x')
    ax2.set_ylabel('y')
    ax2.set_zlabel('u')
    fig.colorbar(surf2, ax=ax2, shrink=0.5)

    # Error
    ax3 = fig.add_subplot(3, 4, 3, projection='3d')
    u_error = np.abs(u_pred - u_true)
    surf3 = ax3.plot_surface(X, Y, u_error, cmap='Reds', alpha=0.9)
    ax3.set_title(f'|Error| u (MAE: {np.mean(u_error):.4e})', fontweight='bold')
    ax3.set_xlabel('x')
    ax3.set_ylabel('y')
    ax3.set_zlabel('|error|')
    fig.colorbar(surf3, ax=ax3, shrink=0.5)

    # Contour
    ax4 = fig.add_subplot(3, 4, 4)
    contour = ax4.contourf(X, Y, u_pred, levels=20, cmap='viridis')
    ax4.contour(X, Y, u_true, levels=10, colors='white', linewidths=0.5, alpha=0.5)
    ax4.set_title('u-velocity Contours', fontweight='bold')
    ax4.set_xlabel('x')
    ax4.set_ylabel('y')
    fig.colorbar(contour, ax=ax4)

    # Row 2: v-velocity
    # Predicted
    ax5 = fig.add_subplot(3, 4, 5, projection='3d')
    surf5 = ax5.plot_surface(X, Y, v_pred, cmap='plasma', alpha=0.9)
    ax5.set_title('Predicted v-velocity', fontweight='bold')
    ax5.set_xlabel('x')
    ax5.set_ylabel('y')
    ax5.set_zlabel('v')
    fig.colorbar(surf5, ax=ax5, shrink=0.5)

    # True
    ax6 = fig.add_subplot(3, 4, 6, projection='3d')
    surf6 = ax6.plot_surface(X, Y, v_true, cmap='plasma', alpha=0.9)
    ax6.set_title('True v-velocity', fontweight='bold')
    ax6.set_xlabel('x')
    ax6.set_ylabel('y')
    ax6.set_zlabel('v')
    fig.colorbar(surf6, ax=ax6, shrink=0.5)

    # Error
    ax7 = fig.add_subplot(3, 4, 7, projection='3d')
    v_error = np.abs(v_pred - v_true)
    surf7 = ax7.plot_surface(X, Y, v_error, cmap='Reds', alpha=0.9)
    ax7.set_title(f'|Error| v (MAE: {np.mean(v_error):.4e})', fontweight='bold')
    ax7.set_xlabel('x')
    ax7.set_ylabel('y')
    ax7.set_zlabel('|error|')
    fig.colorbar(surf7, ax=ax7, shrink=0.5)

    # Quiver
    ax8 = fig.add_subplot(3, 4, 8)
    skip = max(nx // 15, 1)
    ax8.quiver(X[::skip, ::skip], Y[::skip, ::skip],
              u_pred[::skip, ::skip], v_pred[::skip, ::skip],
              scale=10, color='blue', alpha=0.7, label='Predicted')
    ax8.quiver(X[::skip, ::skip], Y[::skip, ::skip],
              u_true[::skip, ::skip], v_true[::skip, ::skip],
              scale=10, color='red', alpha=0.5, label='True')
    ax8.set_title('Velocity Vectors', fontweight='bold')
    ax8.set_xlabel('x')
    ax8.set_ylabel('y')
    ax8.legend()
    ax8.set_aspect('equal')

    # Row 3: Pressure and Divergence
    # Predicted Pressure
    ax9 = fig.add_subplot(3, 4, 9, projection='3d')
    surf9 = ax9.plot_surface(X, Y, p_pred, cmap='coolwarm', alpha=0.9)
    ax9.set_title('Predicted Pressure', fontweight='bold')
    ax9.set_xlabel('x')
    ax9.set_ylabel('y')
    ax9.set_zlabel('p')
    fig.colorbar(surf9, ax=ax9, shrink=0.5)

    # True Pressure
    ax10 = fig.add_subplot(3, 4, 10, projection='3d')
    surf10 = ax10.plot_surface(X, Y, p_true, cmap='coolwarm', alpha=0.9)
    ax10.set_title('True Pressure', fontweight='bold')
    ax10.set_xlabel('x')
    ax10.set_ylabel('y')
    ax10.set_zlabel('p')
    fig.colorbar(surf10, ax=ax10, shrink=0.5)

    # Divergence
    ax11 = fig.add_subplot(3, 4, 11)
    dx = X[1, 0] - X[0, 0] if X.shape[0] > 1 else 1.0
    dy = Y[0, 1] - Y[0, 0] if Y.shape[1] > 1 else 1.0
    du_dx = np.gradient(u_pred, axis=0) / dx
    dv_dy = np.gradient(v_pred, axis=1) / dy
    divergence = du_dx + dv_dy
    mean_div = np.mean(np.abs(divergence))
    im = ax11.imshow(divergence.T, cmap='RdBu_r', origin='lower',
                     extent=[X.min(), X.max(), Y.min(), Y.max()], aspect='auto')
    ax11.set_title(f'Divergence ∇·u\n(Mean |div|: {mean_div:.4e})', fontweight='bold')
    ax11.set_xlabel('x')
    ax11.set_ylabel('y')
    fig.colorbar(im, ax=ax11)

    # Vorticity
    ax12 = fig.add_subplot(3, 4, 12)
    dv_dx = np.gradient(v_pred, axis=0) / dx
    du_dy = np.gradient(u_pred, axis=1) / dy
    vorticity = dv_dx - du_dy
    im = ax12.imshow(vorticity.T, cmap='seismic', origin='lower',
                     extent=[X.min(), X.max(), Y.min(), Y.max()], aspect='auto')
    ax12.set_title('Vorticity (∂v/∂x - ∂u/∂y)', fontweight='bold')
    ax12.set_xlabel('x')
    ax12.set_ylabel('y')
    fig.colorbar(im, ax=ax12)

    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(exist_ok=True, parents=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Flow field comparison saved to {save_path}")

    return fig


def plot_error_analysis(pred_flow: np.ndarray,
                        true_flow: np.ndarray,
                        save_path: Optional[str] = None,
                        title: str = "Error Analysis",
                        figsize: Tuple[int, int] = (16, 10)) -> plt.Figure:
    """
    Plot detailed error analysis.

    Args:
        pred_flow: Predicted flow (nx, ny, 3)
        true_flow: True flow (nx, ny, 3)
        save_path: Path to save the figure
        title: Title of the plot
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    fig.suptitle(title, fontsize=16, fontweight='bold')

    errors = np.abs(pred_flow - true_flow)
    relative_errors = np.abs((pred_flow - true_flow) / (true_flow + 1e-8))

    component_names = ['u-velocity', 'v-velocity', 'pressure']

    for i, name in enumerate(component_names):
        # Absolute error histogram
        ax1 = axes[0, i]
        error_component = errors[:, :, i].flatten()
        ax1.hist(error_component, bins=50, alpha=0.7, color='blue', edgecolor='black')
        ax1.set_xlabel('Absolute Error')
        ax1.set_ylabel('Frequency')
        ax1.set_title(f'{name} - Absolute Error\nMean: {np.mean(error_component):.4e}')
        ax1.grid(True, alpha=0.3)

        # Relative error histogram
        ax2 = axes[1, i]
        rel_error_component = relative_errors[:, :, i].flatten()
        rel_error_component = rel_error_component[rel_error_component < 10]  # Filter outliers
        ax2.hist(rel_error_component, bins=50, alpha=0.7, color='red', edgecolor='black')
        ax2.set_xlabel('Relative Error')
        ax2.set_ylabel('Frequency')
        ax2.set_title(f'{name} - Relative Error\nMean: {np.mean(rel_error_component):.4e}')
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(exist_ok=True, parents=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Error analysis saved to {save_path}")

    return fig


def plot_convergence_analysis(history: Dict[str, List[float]],
                              save_path: Optional[str] = None,
                              title: str = "Convergence Analysis",
                              figsize: Tuple[int, int] = (14, 8)) -> plt.Figure:
    """
    Plot convergence analysis with smoothed curves.

    Args:
        history: Training history dictionary
        save_path: Path to save the figure
        title: Title of the plot
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle(title, fontsize=16, fontweight='bold')

    epochs = np.array(range(len(history.get('total_loss', []))))

    def smooth(values, window=10):
        """Simple moving average smoothing."""
        if len(values) < window:
            return values
        smoothed = np.convolve(values, np.ones(window)/window, mode='valid')
        return np.concatenate([values[:window-1], smoothed])

    # Loss convergence
    if 'total_loss' in history:
        ax = axes[0, 0]
        loss_raw = np.array(history['total_loss'])
        loss_smooth = smooth(loss_raw)
        ax.plot(epochs, loss_raw, 'lightblue', alpha=0.3, label='Raw')
        ax.plot(epochs[:len(loss_smooth)], loss_smooth, 'blue', linewidth=2, label='Smoothed')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('Total Loss Convergence')
        ax.set_yscale('log')
        ax.legend()
        ax.grid(True, alpha=0.3)

    # Loss gradient (rate of change)
    if 'total_loss' in history:
        ax = axes[0, 1]
        loss_gradient = np.gradient(history['total_loss'])
        ax.plot(epochs, loss_gradient, 'purple', linewidth=1.5)
        ax.axhline(y=0, color='red', linestyle='--', alpha=0.5)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss Gradient')
        ax.set_title('Loss Rate of Change')
        ax.grid(True, alpha=0.3)

    # Accuracy convergence
    if 'accuracy' in history:
        ax = axes[1, 0]
        acc_raw = np.array(history['accuracy'])
        acc_smooth = smooth(acc_raw)
        ax.plot(epochs, acc_raw, 'lightgreen', alpha=0.3, label='Raw')
        ax.plot(epochs[:len(acc_smooth)], acc_smooth, 'green', linewidth=2, label='Smoothed')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Accuracy')
        ax.set_title('Accuracy Convergence')
        ax.legend()
        ax.grid(True, alpha=0.3)

    # Learning rate or loss components balance
    if 'data_loss' in history and 'physics_loss' in history:
        ax = axes[1, 1]
        data_contrib = np.array(history['data_loss'])
        physics_contrib = np.array(history['physics_loss'])

        # Normalize to show relative importance
        total = data_contrib + physics_contrib
        data_norm = data_contrib / total
        physics_norm = physics_contrib / total

        ax.stackplot(epochs, data_norm, physics_norm,
                    labels=['Data Loss', 'Physics Loss'],
                    colors=['#3498db', '#e74c3c'], alpha=0.7)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Relative Contribution')
        ax.set_title('Loss Component Balance')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 1])

    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(exist_ok=True, parents=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Convergence analysis saved to {save_path}")

    return fig


def save_all_plots(pred_flow: np.ndarray,
                   true_flow: np.ndarray,
                   history: Dict[str, List[float]],
                   coords: Optional[np.ndarray] = None,
                   prefix: str = "result") -> List[Path]:
    """
    Generate and save all visualization plots.

    Args:
        pred_flow: Predicted flow field
        true_flow: True flow field
        history: Training history
        coords: Coordinate meshgrid (optional)
        prefix: Prefix for saved files

    Returns:
        List of saved file paths
    """
    saved_files = []

    # Training history
    path = RESULTS_DIR / f"{prefix}_training_history.png"
    plot_training_history(history, save_path=str(path))
    saved_files.append(path)

    # Flow field comparison
    path = RESULTS_DIR / f"{prefix}_flow_comparison.png"
    plot_flow_field_comparison(pred_flow, true_flow, coords, save_path=str(path))
    saved_files.append(path)

    # Error analysis
    path = RESULTS_DIR / f"{prefix}_error_analysis.png"
    plot_error_analysis(pred_flow, true_flow, save_path=str(path))
    saved_files.append(path)

    # Convergence analysis
    path = RESULTS_DIR / f"{prefix}_convergence.png"
    plot_convergence_analysis(history, save_path=str(path))
    saved_files.append(path)

    logger.info(f"All plots saved. Total: {len(saved_files)} files")
    return saved_files
