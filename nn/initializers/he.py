"""
He Initializer - Optimal initialization for ReLU activations.

This module implements He initialization (also known as Kaiming initialization),
which is designed specifically for ReLU and its variants.

Reference:
    He, K., Zhang, X., Ren, S., & Sun, J. (2015). Delving deep into rectifiers:
    Surpassing human-level performance on imagenet classification. ICCV.
"""

import numpy as np
from typing import Tuple


class HeInitializer:
    """
    He/Kaiming weight initializer.
    
    This initializer is designed specifically for ReLU and Leaky ReLU activations.
    It accounts for the fact that ReLU sets half of its inputs to zero.
    
    Two modes are available:
    - 'uniform': U(-limit, limit) where limit = sqrt(6 / fan_in)
    - 'normal': N(0, std) where std = sqrt(2 / fan_in)
    
    Parameters
    ----------
    mode : str, optional
        Either 'uniform' or 'normal'. Default is 'normal'.
    seed : int, optional
        Random seed for reproducibility. Default is None.
    
    Examples
    --------
    >>> init = HeInitializer(mode='normal')
    >>> weights = init.initialize((784, 256))
    >>> weights.shape
    (784, 256)
    """
    
    def __init__(self, mode: str = 'normal', seed: int = None):
        """Initialize the He initializer."""
        if mode not in ['uniform', 'normal']:
            raise ValueError(f"Mode must be 'uniform' or 'normal', got {mode}")
        
        self.mode = mode
        self.seed = seed
        
        if seed is not None:
            np.random.seed(seed)
    
    def initialize(self, shape: Tuple[int, ...]) -> np.ndarray:
        """
        Initialize weights using He initialization.
        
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
            fan_in = shape[0]
        else:
            fan_in = shape[0]
        
        if self.mode == 'uniform':
            # U(-limit, limit) where limit = sqrt(6 / fan_in)
            limit = np.sqrt(6.0 / fan_in)
            return np.random.uniform(-limit, limit, shape)
        else:
            # N(0, std) where std = sqrt(2 / fan_in)
            std = np.sqrt(2.0 / fan_in)
            return np.random.normal(0, std, shape)
    
    def __repr__(self) -> str:
        """String representation of the initializer."""
        return f"HeInitializer(mode='{self.mode}')"

