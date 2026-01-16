"""
Base Loss class - Abstract base class for all loss functions.

This module defines the interface that all loss functions must implement.
"""

from abc import ABC, abstractmethod
from typing import Tuple
import numpy as np


class Loss(ABC):
    """
    Abstract base class for all loss functions.
    
    All loss functions must implement forward (to compute the loss value)
    and backward (to compute the gradient) methods.
    
    Attributes
    ----------
    name : str
        Name of the loss function.
    
    Examples
    --------
    >>> class CustomLoss(Loss):
    ...     def forward(self, y_pred, y_true):
    ...         return np.mean((y_pred - y_true) ** 2)
    ...     def backward(self, y_pred, y_true):
    ...         return 2 * (y_pred - y_true) / y_true.size
    """
    
    def __init__(self, name: str = "Loss"):
        """
        Initialize the base loss.
        
        Parameters
        ----------
        name : str, optional
            Name for the loss function. Default is "Loss".
        """
        self.name = name
    
    @abstractmethod
    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """
        Compute the loss value.
        
        Parameters
        ----------
        y_pred : np.ndarray
            Predicted values from the model.
        y_true : np.ndarray
            Ground truth values.
        
        Returns
        -------
        float
            The computed loss value.
        """
        pass
    
    @abstractmethod
    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        """
        Compute the gradient of the loss with respect to predictions.
        
        Parameters
        ----------
        y_pred : np.ndarray
            Predicted values from the model.
        y_true : np.ndarray
            Ground truth values.
        
        Returns
        -------
        np.ndarray
            Gradient of the loss with respect to y_pred.
        """
        pass
    
    def __call__(self, y_pred: np.ndarray, y_true: np.ndarray) -> Tuple[float, np.ndarray]:
        """
        Compute loss and gradient in one call.
        
        Parameters
        ----------
        y_pred : np.ndarray
            Predicted values from the model.
        y_true : np.ndarray
            Ground truth values.
        
        Returns
        -------
        tuple
            (loss_value, gradient)
        """
        return self.forward(y_pred, y_true), self.backward(y_pred, y_true)
    
    def __repr__(self) -> str:
        """String representation of the loss."""
        return f"{self.name}()"

