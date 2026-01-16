"""
Sigmoid activation function.

The sigmoid function squashes inputs to the range (0, 1), making it
useful for binary classification outputs and gates in recurrent networks.
"""

import numpy as np
from typing import Optional
from nn.layers.base import Layer


class Sigmoid(Layer):
    """
    Sigmoid activation function: f(x) = 1 / (1 + exp(-x))
    
    Properties:
    - Output range: (0, 1)
    - Smooth and differentiable
    - Can suffer from vanishing gradients for large |x|
    - Outputs are not zero-centered
    
    The derivative is: f'(x) = f(x) * (1 - f(x))
    
    Examples
    --------
    >>> sigmoid = Sigmoid()
    >>> x = np.array([[0, 1, -1], [2, -2, 0]])
    >>> sigmoid.forward(x)
    array([[0.5       , 0.73105858, 0.26894142],
           [0.88079708, 0.11920292, 0.5       ]])
    """
    
    def __init__(self, name: Optional[str] = None):
        """Initialize the Sigmoid activation."""
        super().__init__(name=name or "Sigmoid")
        self.trainable = False
    
    def forward(self, input_data: np.ndarray) -> np.ndarray:
        """
        Forward pass: apply sigmoid.
        
        Uses numerically stable implementation to avoid overflow.
        
        Parameters
        ----------
        input_data : np.ndarray
            Input data of any shape.
        
        Returns
        -------
        np.ndarray
            Sigmoid applied element-wise.
        """
        self.input = input_data
        # Numerically stable sigmoid
        # For x >= 0: 1 / (1 + exp(-x))
        # For x < 0: exp(x) / (1 + exp(x))
        pos_mask = input_data >= 0
        neg_mask = ~pos_mask
        
        result = np.zeros_like(input_data, dtype=np.float64)
        result[pos_mask] = 1 / (1 + np.exp(-input_data[pos_mask]))
        exp_x = np.exp(input_data[neg_mask])
        result[neg_mask] = exp_x / (1 + exp_x)
        
        self.output = result
        return self.output
    
    def backward(self, output_gradient: np.ndarray, learning_rate: float = 0.01) -> np.ndarray:
        """
        Backward pass: compute gradient.
        
        The derivative of sigmoid is: σ(x) * (1 - σ(x))
        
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
        # Derivative: sigmoid(x) * (1 - sigmoid(x))
        sigmoid_derivative = self.output * (1 - self.output)
        return output_gradient * sigmoid_derivative
    
    def __repr__(self) -> str:
        """String representation."""
        return "Sigmoid()"

