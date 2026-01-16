"""
Weight visualization utilities.

This module provides functions to visualize neural network weights
as heatmaps and histograms, useful for understanding and debugging models.
"""

import numpy as np
from typing import Optional, List


def plot_weights(
    model,
    layer_indices: Optional[List[int]] = None,
    figsize_per_layer: tuple = (8, 6),
    save_path: Optional[str] = None
) -> None:
    """
    Plot weight matrices as heatmaps.
    
    Parameters
    ----------
    model : Sequential
        Model to visualize.
    layer_indices : list, optional
        Indices of layers to visualize. If None, shows all trainable layers.
    figsize_per_layer : tuple, optional
        Figure size per layer.
    save_path : str, optional
        Base path to save figures. Will append layer index.
    
    Examples
    --------
    >>> plot_weights(model)
    >>> plot_weights(model, layer_indices=[0, 2])
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is required for plotting.")
        return
    
    # Get trainable layers
    trainable_layers = [
        (i, layer) for i, layer in enumerate(model.layers)
        if layer.trainable and layer.get_params()
    ]
    
    if layer_indices is not None:
        trainable_layers = [
            (i, layer) for i, layer in trainable_layers
            if i in layer_indices
        ]
    
    for idx, layer in trainable_layers:
        params = layer.get_params()
        
        if 'weights' in params:
            weights = params['weights']
            
            plt.figure(figsize=figsize_per_layer)
            
            # Create heatmap
            im = plt.imshow(weights, cmap='RdBu_r', aspect='auto')
            plt.colorbar(im, label='Weight Value')
            
            plt.xlabel('Output Neurons', fontsize=12)
            plt.ylabel('Input Features', fontsize=12)
            plt.title(f'Layer {idx}: {layer} - Weight Matrix', fontsize=14)
            
            # Add weight statistics
            stats_text = f'Mean: {weights.mean():.4f}\nStd: {weights.std():.4f}\nMin: {weights.min():.4f}\nMax: {weights.max():.4f}'
            plt.text(
                1.02, 0.5, stats_text,
                transform=plt.gca().transAxes,
                fontsize=10,
                verticalalignment='center',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
            )
            
            plt.tight_layout()
            
            if save_path:
                path = f"{save_path}_layer{idx}.png"
                plt.savefig(path, dpi=150, bbox_inches='tight')
                print(f"Figure saved to {path}")
            else:
                plt.show()


def plot_weight_histograms(
    model,
    layer_indices: Optional[List[int]] = None,
    bins: int = 50,
    figsize: tuple = (12, 4),
    save_path: Optional[str] = None
) -> None:
    """
    Plot histograms of weight distributions.
    
    Parameters
    ----------
    model : Sequential
        Model to visualize.
    layer_indices : list, optional
        Indices of layers to visualize.
    bins : int, optional
        Number of histogram bins. Default is 50.
    figsize : tuple, optional
        Figure size.
    save_path : str, optional
        Path to save the figure.
    
    Examples
    --------
    >>> plot_weight_histograms(model)
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is required for plotting.")
        return
    
    # Get trainable layers
    trainable_layers = [
        (i, layer) for i, layer in enumerate(model.layers)
        if layer.trainable and layer.get_params()
    ]
    
    if layer_indices is not None:
        trainable_layers = [
            (i, layer) for i, layer in trainable_layers
            if i in layer_indices
        ]
    
    n_layers = len(trainable_layers)
    if n_layers == 0:
        print("No trainable layers to visualize.")
        return
    
    fig, axes = plt.subplots(1, n_layers, figsize=(figsize[0], figsize[1]))
    if n_layers == 1:
        axes = [axes]
    
    for ax, (idx, layer) in zip(axes, trainable_layers):
        params = layer.get_params()
        
        if 'weights' in params:
            weights = params['weights'].flatten()
            
            ax.hist(weights, bins=bins, color='steelblue', alpha=0.7, edgecolor='black')
            ax.axvline(weights.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {weights.mean():.3f}')
            ax.axvline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)
            
            ax.set_xlabel('Weight Value', fontsize=10)
            ax.set_ylabel('Frequency', fontsize=10)
            ax.set_title(f'Layer {idx}\nStd: {weights.std():.3f}', fontsize=12)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
    
    plt.suptitle('Weight Distributions', fontsize=14, y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    else:
        plt.show()


def plot_gradient_flow(
    model,
    figsize: tuple = (10, 6),
    save_path: Optional[str] = None
) -> None:
    """
    Plot gradient magnitudes through layers to detect vanishing/exploding gradients.
    
    Parameters
    ----------
    model : Sequential
        Model after backward pass (gradients should be computed).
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
    
    gradient_means = []
    gradient_stds = []
    layer_names = []
    
    for i, layer in enumerate(model.layers):
        grads = layer.get_gradients()
        if grads and 'weights' in grads and grads['weights'] is not None:
            grad = grads['weights']
            gradient_means.append(np.abs(grad).mean())
            gradient_stds.append(grad.std())
            layer_names.append(f'Layer {i}')
    
    if not gradient_means:
        print("No gradients found. Make sure to run backward pass first.")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    x = np.arange(len(layer_names))
    
    # Mean gradient magnitude
    axes[0].bar(x, gradient_means, color='steelblue', alpha=0.7)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(layer_names, rotation=45, ha='right')
    axes[0].set_ylabel('Mean |Gradient|', fontsize=12)
    axes[0].set_title('Mean Gradient Magnitude', fontsize=14)
    axes[0].set_yscale('log')
    axes[0].grid(True, alpha=0.3)
    
    # Gradient std
    axes[1].bar(x, gradient_stds, color='coral', alpha=0.7)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(layer_names, rotation=45, ha='right')
    axes[1].set_ylabel('Gradient Std', fontsize=12)
    axes[1].set_title('Gradient Standard Deviation', fontsize=14)
    axes[1].set_yscale('log')
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle('Gradient Flow Analysis', fontsize=14, y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    else:
        plt.show()


def plot_activation_distributions(
    model,
    X: np.ndarray,
    layer_indices: Optional[List[int]] = None,
    bins: int = 50,
    save_path: Optional[str] = None
) -> None:
    """
    Plot distributions of activations for each layer.
    
    Parameters
    ----------
    model : Sequential
        Model to analyze.
    X : np.ndarray
        Input data to pass through the model.
    layer_indices : list, optional
        Indices of layers to visualize.
    bins : int, optional
        Number of histogram bins.
    save_path : str, optional
        Path to save the figure.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is required for plotting.")
        return
    
    # Forward pass to get activations
    activations = []
    output = X
    for layer in model.layers:
        output = layer.forward(output)
        activations.append(output.copy())
    
    if layer_indices is not None:
        activations = [(i, activations[i]) for i in layer_indices]
    else:
        activations = list(enumerate(activations))
    
    n_layers = len(activations)
    cols = min(4, n_layers)
    rows = (n_layers + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows))
    axes = np.array(axes).flatten()
    
    for ax, (idx, act) in zip(axes, activations):
        act_flat = act.flatten()
        ax.hist(act_flat, bins=bins, color='steelblue', alpha=0.7, edgecolor='black')
        ax.axvline(act_flat.mean(), color='red', linestyle='--', linewidth=2)
        ax.set_title(f'Layer {idx}: {model.layers[idx].__class__.__name__}', fontsize=10)
        ax.set_xlabel('Activation Value', fontsize=8)
        ax.grid(True, alpha=0.3)
    
    # Hide unused axes
    for ax in axes[len(activations):]:
        ax.set_visible(False)
    
    plt.suptitle('Activation Distributions', fontsize=14, y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    else:
        plt.show()

