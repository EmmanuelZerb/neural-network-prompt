"""
Random Initializer - Basic random weight initialization.

This module provides simple random initialization strategies.
"""

import numpy as np
from typing import Tuple


class RandomInitializer:
    """
    Random weight initializer.
    
    Initializes weights with random values from a uniform or normal distribution.
    
    Parameters
    ----------
    distribution : str, optional
        Type of distribution: 'uniform' or 'normal'. Default is 'uniform'.
    low : float, optional
        Lower bound for uniform distribution. Default is -0.5.
    high : float, optional
        Upper bound for uniform distribution. Default is 0.5.
    mean : float, optional
        Mean for normal distribution. Default is 0.0.
    std : float, optional
        Standard deviation for normal distribution. Default is 0.1.
    seed : int, optional
        Random seed for reproducibility. Default is None.
    
    Examples
    --------
    >>> init = RandomInitializer(distribution='normal', mean=0, std=0.1)
    >>> weights = init.initialize((100, 50))
    >>> weights.shape
    (100, 50)
    """
    
    def __init__(
        self,
        distribution: str = 'uniform',
        low: float = -0.5,
        high: float = 0.5,
        mean: float = 0.0,
        std: float = 0.1,
        seed: int = None
    ):
        """Initialize the random initializer."""
        self.distribution = distribution
        self.low = low
        self.high = high
        self.mean = mean
        self.std = std
        self.seed = seed
        
        if seed is not None:
            np.random.seed(seed)
    
    def initialize(self, shape: Tuple[int, ...]) -> np.ndarray:
        """
        Initialize weights with random values.
        
        Parameters
        ----------
        shape : tuple of int
            Shape of the weight matrix to initialize.
        
        Returns
        -------
        np.ndarray
            Initialized weight matrix.
        """
        if self.distribution == 'uniform':
            return np.random.uniform(self.low, self.high, shape)
        elif self.distribution == 'normal':
            return np.random.normal(self.mean, self.std, shape)
        else:
            raise ValueError(f"Unknown distribution: {self.distribution}")
    
    def __repr__(self) -> str:
        """String representation of the initializer."""
        if self.distribution == 'uniform':
            return f"RandomInitializer(uniform, low={self.low}, high={self.high})"
        return f"RandomInitializer(normal, mean={self.mean}, std={self.std})"

