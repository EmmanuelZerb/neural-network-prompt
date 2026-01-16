"""
Tanh (Hyperbolic Tangent) activation function.

The tanh function squashes inputs to the range (-1, 1), making it
useful when zero-centered outputs are desired.
"""

import numpy as np
from typing import Optional
from nn.layers.base import Layer


class Tanh(Layer):
    """
    Tanh activation function: f(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x))
    
    Properties:
    - Output range: (-1, 1)
    - Zero-centered (unlike sigmoid)
    - Smooth and differentiable
    - Can suffer from vanishing gradients for large |x|
    
    The derivative is: f'(x) = 1 - f(x)²
    
    Examples
    --------
    >>> tanh = Tanh()
    >>> x = np.array([[0, 1, -1], [2, -2, 0]])
    >>> tanh.forward(x)
    array([[ 0.        ,  0.76159416, -0.76159416],
           [ 0.96402758, -0.96402758,  0.        ]])
    """
    
    def __init__(self, name: Optional[str] = None):
        """Initialize the Tanh activation."""
        super().__init__(name=name or "Tanh")
        self.trainable = False
    
    def forward(self, input_data: np.ndarray) -> np.ndarray:
        """
        Forward pass: apply tanh.
        
        Parameters
        ----------
        input_data : np.ndarray
            Input data of any shape.
        
        Returns
        -------
        np.ndarray
            Tanh applied element-wise.
        """
        self.input = input_data
        self.output = np.tanh(input_data)
        return self.output
    
    def backward(self, output_gradient: np.ndarray, learning_rate: float = 0.01) -> np.ndarray:
        """
        Backward pass: compute gradient.
        
        The derivative of tanh is: 1 - tanh(x)²
        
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
        # Derivative: 1 - tanh(x)²
        tanh_derivative = 1 - self.output ** 2
        return output_gradient * tanh_derivative
    
    def __repr__(self) -> str:
        """String representation."""
        return "Tanh()"

