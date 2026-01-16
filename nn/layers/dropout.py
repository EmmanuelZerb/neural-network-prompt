"""
Dropout Layer implementation.

This module provides a dropout layer for regularization during training.
Dropout randomly sets a fraction of input units to 0 at each update during
training, which helps prevent overfitting.

Reference:
    Srivastava, N., et al. (2014). Dropout: A simple way to prevent neural
    networks from overfitting. JMLR.
"""

import numpy as np
from typing import Optional
from nn.layers.base import Layer


class Dropout(Layer):
    """
    Dropout layer for regularization.
    
    During training, randomly sets a fraction of inputs to zero.
    During inference, all inputs are passed through (with appropriate scaling).
    
    Parameters
    ----------
    rate : float
        Fraction of inputs to drop. Must be between 0 and 1.
        E.g., rate=0.3 means 30% of inputs are dropped.
    seed : int, optional
        Random seed for reproducibility. Default is None.
    name : str, optional
        Name for the layer.
    
    Attributes
    ----------
    mask : np.ndarray
        Binary mask used during training (1 = keep, 0 = drop).
    
    Notes
    -----
    We use inverted dropout, where we scale the activations during training
    by 1/(1-rate) so that we don't need to scale during inference.
    
    Examples
    --------
    >>> dropout = Dropout(rate=0.3)
    >>> dropout.training = True
    >>> x = np.ones((32, 100))
    >>> output = dropout.forward(x)
    >>> # About 70% of values should be non-zero (scaled by 1/0.7)
    """
    
    def __init__(self, rate: float = 0.5, seed: Optional[int] = None, name: Optional[str] = None):
        """Initialize the Dropout layer."""
        super().__init__(name=name or f"Dropout({rate})")
        
        if not 0 <= rate < 1:
            raise ValueError(f"Dropout rate must be in [0, 1), got {rate}")
        
        self.rate = rate
        self.seed = seed
        self.mask: Optional[np.ndarray] = None
        self.trainable = False  # No trainable parameters
        
        if seed is not None:
            np.random.seed(seed)
    
    def forward(self, input_data: np.ndarray) -> np.ndarray:
        """
        Forward pass: apply dropout during training.
        
        Parameters
        ----------
        input_data : np.ndarray
            Input data of any shape.
        
        Returns
        -------
        np.ndarray
            Output with same shape as input. During training, random elements
            are zeroed and remaining are scaled. During inference, input is
            passed through unchanged.
        """
        self.input = input_data
        
        if self.training and self.rate > 0:
            # Create binary mask (1 = keep, 0 = drop)
            self.mask = (np.random.random(input_data.shape) > self.rate).astype(np.float64)
            # Apply mask and scale by 1/(1-rate) (inverted dropout)
            self.output = input_data * self.mask / (1 - self.rate)
        else:
            # During inference, pass through unchanged
            self.output = input_data.copy()
        
        return self.output
    
    def backward(self, output_gradient: np.ndarray, learning_rate: float = 0.01) -> np.ndarray:
        """
        Backward pass: apply same mask to gradients.
        
        Parameters
        ----------
        output_gradient : np.ndarray
            Gradient of loss w.r.t. output.
        learning_rate : float, optional
            Not used (no trainable parameters).
        
        Returns
        -------
        np.ndarray
            Gradient of loss w.r.t. input.
        """
        if self.training and self.rate > 0:
            # Same mask and scaling as forward pass
            return output_gradient * self.mask / (1 - self.rate)
        else:
            return output_gradient
    
    def __repr__(self) -> str:
        """String representation of the layer."""
        return f"Dropout(rate={self.rate})"

