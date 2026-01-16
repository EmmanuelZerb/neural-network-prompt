"""
Decision boundary visualization for 2D classification problems.

This module provides functions to visualize decision boundaries
learned by neural networks on 2D input data.
"""

import numpy as np
from typing import Optional, Tuple


def plot_decision_boundary(
    model,
    X: np.ndarray,
    y: np.ndarray,
    resolution: int = 100,
    figsize: tuple = (10, 8),
    title: str = "Decision Boundary",
    save_path: Optional[str] = None,
    cmap: str = 'RdYlBu'
) -> None:
    """
    Plot decision boundary for 2D classification.
    
    Parameters
    ----------
    model : Sequential
        Trained model to visualize.
    X : np.ndarray
        Input data of shape (n_samples, 2).
    y : np.ndarray
        Target labels.
    resolution : int, optional
        Grid resolution. Default is 100.
    figsize : tuple, optional
        Figure size. Default is (10, 8).
    title : str, optional
        Plot title.
    save_path : str, optional
        Path to save the figure.
    cmap : str, optional
        Colormap for regions. Default is 'RdYlBu'.
    
    Examples
    --------
    >>> # Train a model on 2D data
    >>> plot_decision_boundary(model, X, y)
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
    except ImportError:
        print("matplotlib is required for plotting.")
        return
    
    if X.shape[1] != 2:
        print("Decision boundary visualization requires 2D input data.")
        return
    
    # Create mesh grid
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, resolution),
        np.linspace(y_min, y_max, resolution)
    )
    
    # Predict on mesh grid
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    Z = model.predict(grid_points)
    
    # Convert predictions to class labels
    if Z.shape[-1] == 1:
        # Binary classification
        Z = (Z > 0.5).astype(int)
    else:
        # Multi-class classification
        Z = np.argmax(Z, axis=-1)
    
    Z = Z.reshape(xx.shape)
    
    # Plot
    plt.figure(figsize=figsize)
    
    # Plot decision regions
    plt.contourf(xx, yy, Z, alpha=0.4, cmap=cmap)
    plt.contour(xx, yy, Z, colors='k', linewidths=0.5, alpha=0.5)
    
    # Plot data points
    if len(y.shape) > 1 and y.shape[-1] > 1:
        y_classes = np.argmax(y, axis=-1)
    elif len(y.shape) > 1:
        y_classes = y.flatten()
    else:
        y_classes = y
    
    unique_classes = np.unique(y_classes)
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_classes)))
    
    for cls, color in zip(unique_classes, colors):
        mask = y_classes == cls
        plt.scatter(
            X[mask, 0], X[mask, 1],
            c=[color], label=f'Class {int(cls)}',
            edgecolors='black', s=50, alpha=0.8
        )
    
    plt.xlabel('Feature 1', fontsize=12)
    plt.ylabel('Feature 2', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    else:
        plt.show()


def plot_decision_boundary_animated(
    models: list,
    X: np.ndarray,
    y: np.ndarray,
    epochs: list,
    resolution: int = 50,
    figsize: tuple = (10, 8),
    save_path: Optional[str] = None
) -> None:
    """
    Create animated visualization of decision boundary during training.
    
    Parameters
    ----------
    models : list
        List of model states at different epochs.
    X : np.ndarray
        Input data of shape (n_samples, 2).
    y : np.ndarray
        Target labels.
    epochs : list
        Epoch numbers corresponding to each model.
    resolution : int, optional
        Grid resolution.
    figsize : tuple, optional
        Figure size.
    save_path : str, optional
        Path to save animation (requires .gif extension).
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation
    except ImportError:
        print("matplotlib is required for animation.")
        return
    
    # Create mesh grid
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, resolution),
        np.linspace(y_min, y_max, resolution)
    )
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Get class labels
    if len(y.shape) > 1 and y.shape[-1] > 1:
        y_classes = np.argmax(y, axis=-1)
    elif len(y.shape) > 1:
        y_classes = y.flatten()
    else:
        y_classes = y
    
    def update(frame):
        ax.clear()
        model = models[frame]
        epoch = epochs[frame]
        
        # Predict
        Z = model.predict(grid_points)
        if Z.shape[-1] == 1:
            Z = (Z > 0.5).astype(int)
        else:
            Z = np.argmax(Z, axis=-1)
        Z = Z.reshape(xx.shape)
        
        # Plot
        ax.contourf(xx, yy, Z, alpha=0.4, cmap='RdYlBu')
        
        unique_classes = np.unique(y_classes)
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_classes)))
        
        for cls, color in zip(unique_classes, colors):
            mask = y_classes == cls
            ax.scatter(X[mask, 0], X[mask, 1], c=[color], edgecolors='black', s=50)
        
        ax.set_title(f'Epoch {epoch}', fontsize=14)
        ax.set_xlabel('Feature 1')
        ax.set_ylabel('Feature 2')
        
        return ax,
    
    anim = FuncAnimation(fig, update, frames=len(models), interval=200, blit=False)
    
    if save_path:
        anim.save(save_path, writer='pillow', fps=5)
        print(f"Animation saved to {save_path}")
    else:
        plt.show()

