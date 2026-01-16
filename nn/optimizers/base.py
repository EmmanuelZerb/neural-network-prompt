"""
Base Optimizer class - Abstract base class for all optimizers.

This module defines the interface that all optimizers must implement.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Any
import numpy as np


class Optimizer(ABC):
    """
    Abstract base class for all optimizers.
    
    Optimizers are responsible for updating model parameters based on
    computed gradients during backpropagation.
    
    Attributes
    ----------
    lr : float
        Learning rate for parameter updates.
    name : str
        Name of the optimizer.
    
    Examples
    --------
    >>> class CustomOptimizer(Optimizer):
    ...     def update(self, params, grads):
    ...         for key in params:
    ...             params[key] -= self.lr * grads[key]
    """
    
    def __init__(self, learning_rate: float = 0.01, name: str = "Optimizer"):
        """
        Initialize the base optimizer.
        
        Parameters
        ----------
        learning_rate : float, optional
            Learning rate for parameter updates. Default is 0.01.
        name : str, optional
            Name for the optimizer. Default is "Optimizer".
        """
        self.lr = learning_rate
        self.name = name
        self._iterations = 0
    
    @abstractmethod
    def update(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]) -> None:
        """
        Update parameters using computed gradients.
        
        Parameters
        ----------
        params : dict
            Dictionary of parameter names to parameter arrays.
        grads : dict
            Dictionary of parameter names to gradient arrays.
        
        Notes
        -----
        This method should update params in-place.
        """
        pass
    
    def step(self) -> None:
        """
        Increment the iteration counter.
        
        Called after each parameter update.
        """
        self._iterations += 1
    
    def get_config(self) -> Dict[str, Any]:
        """
        Get optimizer configuration.
        
        Returns
        -------
        dict
            Configuration dictionary.
        """
        return {
            "name": self.name,
            "learning_rate": self.lr,
            "iterations": self._iterations
        }
    
    def set_lr(self, learning_rate: float) -> None:
        """
        Set the learning rate.
        
        Parameters
        ----------
        learning_rate : float
            New learning rate value.
        """
        self.lr = learning_rate
    
    def __repr__(self) -> str:
        """String representation of the optimizer."""
        return f"{self.name}(lr={self.lr})"

