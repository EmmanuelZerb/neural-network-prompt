"""
Xavier/Glorot Initializer - Optimal initialization for sigmoid/tanh activations.

This module implements Xavier initialization (also known as Glorot initialization),
which is designed to keep the variance of activations and gradients roughly the same
across all layers.

Reference:
    Glorot, X., & Bengio, Y. (2010). Understanding the difficulty of training 
    deep feedforward neural networks. AISTATS.
"""

import numpy as np
from typing import Tuple


class XavierInitializer:
    """
    Xavier/Glorot weight initializer.
    
    This initializer is designed to keep the scale of gradients roughly the same
    in all layers. It works best with tanh and sigmoid activations.
    
    Two modes are available:
    - 'uniform': U(-limit, limit) where limit = sqrt(6 / (fan_in + fan_out))
    - 'normal': N(0, std) where std = sqrt(2 / (fan_in + fan_out))
    
    Parameters
    ----------
    mode : str, optional
        Either 'uniform' or 'normal'. Default is 'uniform'.
    seed : int, optional
        Random seed for reproducibility. Default is None.
    
    Examples
    --------
    >>> init = XavierInitializer(mode='uniform')
    >>> weights = init.initialize((784, 256))
    >>> weights.shape
    (784, 256)
    >>> np.abs(weights).max() < np.sqrt(6 / (784 + 256))
    True
    """
    
    def __init__(self, mode: str = 'uniform', seed: int = None):
        """Initialize the Xavier initializer."""
        if mode not in ['uniform', 'normal']:
            raise ValueError(f"Mode must be 'uniform' or 'normal', got {mode}")
        
        self.mode = mode
        self.seed = seed
        
        if seed is not None:
            np.random.seed(seed)
    
    def initialize(self, shape: Tuple[int, ...]) -> np.ndarray:
        """
        Initialize weights using Xavier initialization.
        
        Parameters
        ----------
        shape : tuple of int
            Shape of the weight matrix. Expected (fan_in, fan_out).
        
        Returns
        -------
        np.ndarray
            Initialized weight matrix.
        """
        if len(shape) < 2:
            fan_in = fan_out = shape[0]
        else:
            fan_in = shape[0]
            fan_out = shape[1]
        
        if self.mode == 'uniform':
            # U(-limit, limit) where limit = sqrt(6 / (fan_in + fan_out))
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            return np.random.uniform(-limit, limit, shape)
        else:
            # N(0, std) where std = sqrt(2 / (fan_in + fan_out))
            std = np.sqrt(2.0 / (fan_in + fan_out))
            return np.random.normal(0, std, shape)
    
    def __repr__(self) -> str:
        """String representation of the initializer."""
        return f"XavierInitializer(mode='{self.mode}')"

