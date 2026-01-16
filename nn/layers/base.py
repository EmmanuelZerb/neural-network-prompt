"""
Base Layer class - Abstract base class for all layers.

This module defines the interface that all layers must implement.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import numpy as np


class Layer(ABC):
    """
    Abstract base class for all neural network layers.
    
    All layers must implement forward and backward methods for
    the forward pass and backpropagation respectively.
    
    Attributes
    ----------
    input : np.ndarray or None
        The input data from the forward pass, stored for backpropagation.
    output : np.ndarray or None
        The output data from the forward pass.
    trainable : bool
        Whether the layer has trainable parameters.
    training : bool
        Whether the layer is in training mode (affects Dropout, BatchNorm).
    name : str
        Optional name for the layer.
    
    Examples
    --------
    >>> class CustomLayer(Layer):
    ...     def forward(self, input_data):
    ...         self.input = input_data
    ...         self.output = input_data * 2
    ...         return self.output
    ...     def backward(self, output_gradient, learning_rate):
    ...         return output_gradient * 2
    """
    
    def __init__(self, name: Optional[str] = None):
        """
        Initialize the base layer.
        
        Parameters
        ----------
        name : str, optional
            Name for the layer. If None, uses class name.
        """
        self.input: Optional[np.ndarray] = None
        self.output: Optional[np.ndarray] = None
        self.trainable: bool = True
        self.training: bool = True
        self.name: str = name or self.__class__.__name__
    
    @abstractmethod
    def forward(self, input_data: np.ndarray) -> np.ndarray:
        """
        Perform the forward pass.
        
        Parameters
        ----------
        input_data : np.ndarray
            Input data of shape (batch_size, input_size) or appropriate shape.
        
        Returns
        -------
        np.ndarray
            Output of the layer after applying the transformation.
        
        Notes
        -----
        Must store input_data in self.input for use in backward pass.
        """
        pass
    
    @abstractmethod
    def backward(self, output_gradient: np.ndarray, learning_rate: float = 0.01) -> np.ndarray:
        """
        Perform the backward pass (backpropagation).
        
        Parameters
        ----------
        output_gradient : np.ndarray
            Gradient of the loss with respect to the output of this layer.
        learning_rate : float, optional
            Learning rate for parameter updates. Default is 0.01.
        
        Returns
        -------
        np.ndarray
            Gradient of the loss with respect to the input of this layer.
        
        Notes
        -----
        This method should:
        1. Compute gradients with respect to layer parameters (if any)
        2. Update parameters using the learning rate (if trainable)
        3. Return gradient with respect to input for upstream layers
        """
        pass
    
    def get_params(self) -> Dict[str, np.ndarray]:
        """
        Get the trainable parameters of the layer.
        
        Returns
        -------
        dict
            Dictionary containing parameter names and their values.
            Empty dict if layer has no trainable parameters.
        """
        return {}
    
    def set_params(self, params: Dict[str, np.ndarray]) -> None:
        """
        Set the parameters of the layer.
        
        Parameters
        ----------
        params : dict
            Dictionary containing parameter names and their values.
        """
        pass
    
    def get_gradients(self) -> Dict[str, np.ndarray]:
        """
        Get the gradients of trainable parameters.
        
        Returns
        -------
        dict
            Dictionary containing parameter names and their gradients.
        """
        return {}
    
    def set_training(self, training: bool) -> None:
        """
        Set the training mode of the layer.
        
        Parameters
        ----------
        training : bool
            If True, layer is in training mode.
            If False, layer is in inference mode.
        """
        self.training = training
    
    def count_params(self) -> int:
        """
        Count the total number of trainable parameters.
        
        Returns
        -------
        int
            Total number of trainable parameters.
        """
        total = 0
        for param in self.get_params().values():
            total += param.size
        return total
    
    def __repr__(self) -> str:
        """String representation of the layer."""
        return f"{self.name}(trainable={self.trainable})"

