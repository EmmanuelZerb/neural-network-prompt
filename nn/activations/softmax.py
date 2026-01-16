"""
Softmax activation function.

Softmax converts a vector of real numbers into a probability distribution.
It's typically used as the output layer for multi-class classification.
"""

import numpy as np
from typing import Optional
from nn.layers.base import Layer


class Softmax(Layer):
    """
    Softmax activation function: f(x)_i = exp(x_i) / sum(exp(x_j))
    
    Properties:
    - Output sums to 1 (probability distribution)
    - Output range: (0, 1) for each element
    - Amplifies differences between inputs
    - Commonly used with categorical cross-entropy loss
    
    Uses numerically stable implementation by subtracting max before exp.
    
    Examples
    --------
    >>> softmax = Softmax()
    >>> x = np.array([[1, 2, 3], [1, 1, 1]])
    >>> softmax.forward(x)
    array([[0.09003057, 0.24472847, 0.66524096],
           [0.33333333, 0.33333333, 0.33333333]])
    """
    
    def __init__(self, name: Optional[str] = None):
        """Initialize the Softmax activation."""
        super().__init__(name=name or "Softmax")
        self.trainable = False
    
    def forward(self, input_data: np.ndarray) -> np.ndarray:
        """
        Forward pass: apply softmax.
        
        Uses numerically stable implementation:
        softmax(x) = exp(x - max(x)) / sum(exp(x - max(x)))
        
        Parameters
        ----------
        input_data : np.ndarray
            Input data of shape (batch_size, num_classes).
        
        Returns
        -------
        np.ndarray
            Softmax probabilities of same shape.
        """
        self.input = input_data
        
        # Subtract max for numerical stability (prevents overflow)
        shifted = input_data - np.max(input_data, axis=-1, keepdims=True)
        exp_values = np.exp(shifted)
        self.output = exp_values / np.sum(exp_values, axis=-1, keepdims=True)
        
        return self.output
    
    def backward(self, output_gradient: np.ndarray, learning_rate: float = 0.01) -> np.ndarray:
        """
        Backward pass: compute gradient.
        
        The Jacobian of softmax is:
        ∂softmax_i/∂x_j = softmax_i * (δ_ij - softmax_j)
        
        For efficiency, we compute: output_gradient - softmax * sum(output_gradient * softmax)
        
        Note: When combined with categorical cross-entropy loss, the gradient
        simplifies to (y_pred - y_true). This combined gradient is typically
        computed in the loss function for efficiency.
        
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
        # Full softmax Jacobian computation
        # For each sample in batch:
        # J_ij = s_i * (delta_ij - s_j) where s is softmax output
        # dL/dx = J.T @ dL/ds
        
        batch_size = self.output.shape[0]
        input_gradient = np.zeros_like(output_gradient)
        
        for i in range(batch_size):
            # For sample i
            s = self.output[i].reshape(-1, 1)  # (n_classes, 1)
            # Jacobian: diag(s) - s @ s.T
            jacobian = np.diagflat(s) - s @ s.T
            # Gradient: jacobian.T @ output_gradient = jacobian @ output_gradient (symmetric)
            input_gradient[i] = jacobian @ output_gradient[i]
        
        return input_gradient
    
    def __repr__(self) -> str:
        """String representation."""
        return "Softmax()"

