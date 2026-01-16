"""
Mean Squared Error (MSE) loss function.

MSE is commonly used for regression problems. It measures the average
squared difference between predictions and targets.
"""

import numpy as np
from nn.losses.base import Loss


class MSE(Loss):
    """
    Mean Squared Error loss: L = mean((y_pred - y_true)²)
    
    Properties:
    - Penalizes large errors more than small errors (quadratic)
    - Smooth and differentiable everywhere
    - Sensitive to outliers
    - Outputs are always non-negative
    
    The gradient is: dL/dy_pred = 2 * (y_pred - y_true) / n
    
    Examples
    --------
    >>> mse = MSE()
    >>> y_pred = np.array([[1.0], [2.0], [3.0]])
    >>> y_true = np.array([[1.5], [2.0], [2.5]])
    >>> mse.forward(y_pred, y_true)
    0.16666666666666666
    """
    
    def __init__(self):
        """Initialize the MSE loss."""
        super().__init__(name="MSE")
    
    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """
        Compute the MSE loss.
        
        Parameters
        ----------
        y_pred : np.ndarray
            Predicted values of shape (batch_size, output_size).
        y_true : np.ndarray
            Ground truth values of same shape.
        
        Returns
        -------
        float
            Mean squared error.
        """
        return np.mean((y_pred - y_true) ** 2)
    
    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        """
        Compute the gradient of MSE w.r.t. predictions.
        
        Parameters
        ----------
        y_pred : np.ndarray
            Predicted values.
        y_true : np.ndarray
            Ground truth values.
        
        Returns
        -------
        np.ndarray
            Gradient dL/dy_pred = 2 * (y_pred - y_true) / n
        """
        n = y_pred.size
        return 2 * (y_pred - y_true) / n
    
    def __repr__(self) -> str:
        """String representation."""
        return "MSE()"

