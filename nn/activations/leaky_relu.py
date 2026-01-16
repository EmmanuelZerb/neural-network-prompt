"""
Leaky ReLU activation function.

Leaky ReLU is a variant of ReLU that allows a small gradient when the
unit is not active (x < 0), helping to address the "dying ReLU" problem.
"""

import numpy as np
from typing import Optional
from nn.layers.base import Layer


class LeakyReLU(Layer):
    """
    Leaky ReLU activation function: f(x) = x if x > 0 else alpha * x
    
    Properties:
    - Non-linear
    - Allows small gradients for negative inputs
    - Helps prevent "dying ReLU" problem
    - Computationally efficient
    
    Parameters
    ----------
    alpha : float, optional
        Slope for negative inputs. Default is 0.01.
        Common values: 0.01, 0.1, 0.2
    name : str, optional
        Name for the layer.
    
    Examples
    --------
    >>> leaky_relu = LeakyReLU(alpha=0.1)
    >>> x = np.array([[-1, 0, 1], [2, -2, 0.5]])
    >>> leaky_relu.forward(x)
    array([[-0.1,  0. ,  1. ],
           [ 2. , -0.2,  0.5]])
    """
    
    def __init__(self, alpha: float = 0.01, name: Optional[str] = None):
        """Initialize the Leaky ReLU activation."""
        super().__init__(name=name or f"LeakyReLU({alpha})")
        self.alpha = alpha
        self.trainable = False
    
    def forward(self, input_data: np.ndarray) -> np.ndarray:
        """
        Forward pass: apply Leaky ReLU.
        
        Parameters
        ----------
        input_data : np.ndarray
            Input data of any shape.
        
        Returns
        -------
        np.ndarray
            Leaky ReLU applied element-wise.
        """
        self.input = input_data
        self.output = np.where(input_data > 0, input_data, self.alpha * input_data)
        return self.output
    
    def backward(self, output_gradient: np.ndarray, learning_rate: float = 0.01) -> np.ndarray:
        """
        Backward pass: compute gradient.
        
        The derivative of Leaky ReLU is:
        - 1 if x > 0
        - alpha if x <= 0
        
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
        # Derivative: 1 where input > 0, else alpha
        gradient_mask = np.where(self.input > 0, 1.0, self.alpha)
        return output_gradient * gradient_mask
    
    def __repr__(self) -> str:
        """String representation."""
        return f"LeakyReLU(alpha={self.alpha})"

