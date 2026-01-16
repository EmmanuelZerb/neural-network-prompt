"""
ReLU (Rectified Linear Unit) activation function.

ReLU is the most commonly used activation function in deep learning.
It outputs the input directly if positive, otherwise outputs zero.
"""

import numpy as np
from typing import Optional
from nn.layers.base import Layer


class ReLU(Layer):
    """
    ReLU activation function: f(x) = max(0, x)
    
    Properties:
    - Non-linear
    - Computationally efficient
    - Helps with vanishing gradient problem
    - Can suffer from "dying ReLU" (neurons that never activate)
    
    Examples
    --------
    >>> relu = ReLU()
    >>> x = np.array([[-1, 0, 1], [2, -2, 0.5]])
    >>> relu.forward(x)
    array([[0. , 0. , 1. ],
           [2. , 0. , 0.5]])
    """
    
    def __init__(self, name: Optional[str] = None):
        """Initialize the ReLU activation."""
        super().__init__(name=name or "ReLU")
        self.trainable = False
    
    def forward(self, input_data: np.ndarray) -> np.ndarray:
        """
        Forward pass: apply ReLU.
        
        Parameters
        ----------
        input_data : np.ndarray
            Input data of any shape.
        
        Returns
        -------
        np.ndarray
            max(0, input_data) element-wise.
        """
        self.input = input_data
        self.output = np.maximum(0, input_data)
        return self.output
    
    def backward(self, output_gradient: np.ndarray, learning_rate: float = 0.01) -> np.ndarray:
        """
        Backward pass: compute gradient.
        
        The derivative of ReLU is:
        - 1 if x > 0
        - 0 if x <= 0
        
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
        # Derivative: 1 where input > 0, else 0
        return output_gradient * (self.input > 0).astype(np.float64)
    
    def __repr__(self) -> str:
        """String representation."""
        return "ReLU()"

