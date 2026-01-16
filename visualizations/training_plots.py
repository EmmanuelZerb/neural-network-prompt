"""
Training visualization utilities.

This module provides functions to visualize training progress,
including loss curves, accuracy plots, and metrics comparison.
"""

import numpy as np
from typing import Dict, List, Optional


def plot_training_history(
    history: Dict[str, List[float]],
    figsize: tuple = (12, 4),
    save_path: Optional[str] = None
) -> None:
    """
    Plot training history (loss and accuracy curves).
    
    Parameters
    ----------
    history : dict
        Training history from model.fit() containing 'loss', 'accuracy',
        and optionally 'val_loss', 'val_accuracy'.
    figsize : tuple, optional
        Figure size. Default is (12, 4).
    save_path : str, optional
        Path to save the figure. If None, displays plot.
    
    Examples
    --------
    >>> history = model.fit(X_train, y_train, epochs=100)
    >>> plot_training_history(history)
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is required for plotting. Install with: pip install matplotlib")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    epochs = range(1, len(history['loss']) + 1)
    
    # Loss plot
    axes[0].plot(epochs, history['loss'], 'b-', label='Training Loss', linewidth=2)
    if 'val_loss' in history:
        axes[0].plot(epochs, history['val_loss'], 'r--', label='Validation Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training and Validation Loss', fontsize=14)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy plot
    axes[1].plot(epochs, history['accuracy'], 'b-', label='Training Accuracy', linewidth=2)
    if 'val_accuracy' in history:
        axes[1].plot(epochs, history['val_accuracy'], 'r--', label='Validation Accuracy', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].set_title('Training and Validation Accuracy', fontsize=14)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim([0, 1.05])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    else:
        plt.show()


def plot_metrics_comparison(
    histories: Dict[str, Dict[str, List[float]]],
    metric: str = 'loss',
    figsize: tuple = (10, 6),
    save_path: Optional[str] = None
) -> None:
    """
    Compare metrics across multiple training runs.
    
    Parameters
    ----------
    histories : dict
        Dictionary mapping run names to their history dicts.
    metric : str, optional
        Metric to compare ('loss' or 'accuracy'). Default is 'loss'.
    figsize : tuple, optional
        Figure size. Default is (10, 6).
    save_path : str, optional
        Path to save the figure.
    
    Examples
    --------
    >>> histories = {
    ...     'SGD': history_sgd,
    ...     'Adam': history_adam,
    ...     'RMSprop': history_rmsprop
    ... }
    >>> plot_metrics_comparison(histories, metric='loss')
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is required for plotting. Install with: pip install matplotlib")
        return
    
    plt.figure(figsize=figsize)
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(histories)))
    
    for (name, history), color in zip(histories.items(), colors):
        if metric in history:
            epochs = range(1, len(history[metric]) + 1)
            plt.plot(epochs, history[metric], label=name, linewidth=2, color=color)
    
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel(metric.capitalize(), fontsize=12)
    plt.title(f'{metric.capitalize()} Comparison', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    if metric == 'accuracy':
        plt.ylim([0, 1.05])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    else:
        plt.show()


def plot_learning_curves(
    train_sizes: List[int],
    train_scores: List[float],
    val_scores: List[float],
    figsize: tuple = (8, 6),
    save_path: Optional[str] = None
) -> None:
    """
    Plot learning curves (performance vs training set size).
    
    Parameters
    ----------
    train_sizes : list
        Training set sizes.
    train_scores : list
        Training scores for each size.
    val_scores : list
        Validation scores for each size.
    figsize : tuple, optional
        Figure size.
    save_path : str, optional
        Path to save the figure.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is required for plotting.")
        return
    
    plt.figure(figsize=figsize)
    
    plt.plot(train_sizes, train_scores, 'o-', label='Training Score', linewidth=2, markersize=8)
    plt.plot(train_sizes, val_scores, 's-', label='Validation Score', linewidth=2, markersize=8)
    
    plt.xlabel('Training Set Size', fontsize=12)
    plt.ylabel('Score', fontsize=12)
    plt.title('Learning Curves', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()

