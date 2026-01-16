"""
Dense (Fully Connected) Layer implementation.

This module provides a fully connected layer where each input is connected
to each output through a learnable weight.
"""

import numpy as np
from typing import Dict, Optional, Union
from nn.layers.base import Layer
from nn.initializers import XavierInitializer, HeInitializer, RandomInitializer


class Dense(Layer):
    """
    Fully connected (dense) layer.
    
    Implements the transformation: output = input @ weights + bias
    
    Parameters
    ----------
    input_size : int
        Number of input features.
    output_size : int
        Number of output features (neurons in this layer).
    use_bias : bool, optional
        Whether to include a bias term. Default is True.
    initializer : str or object, optional
        Weight initialization strategy. Options: 'xavier', 'he', 'random',
        or a custom initializer object. Default is 'xavier'.
    name : str, optional
        Name for the layer.
    
    Attributes
    ----------
    weights : np.ndarray
        Weight matrix of shape (input_size, output_size).
    bias : np.ndarray or None
        Bias vector of shape (1, output_size) if use_bias=True.
    dW : np.ndarray
        Gradient of loss w.r.t. weights (computed during backward pass).
    db : np.ndarray or None
        Gradient of loss w.r.t. bias (computed during backward pass).
    
    Examples
    --------
    >>> layer = Dense(784, 256, initializer='he')
    >>> x = np.random.randn(32, 784)  # batch of 32 samples
    >>> output = layer.forward(x)
    >>> output.shape
    (32, 256)
    """
    
    def __init__(
        self,
        input_size: int,
        output_size: int,
        use_bias: bool = True,
        initializer: Union[str, object] = 'xavier',
        name: Optional[str] = None
    ):
        """Initialize the Dense layer."""
        super().__init__(name=name or f"Dense({input_size}, {output_size})")
        
        self.input_size = input_size
        self.output_size = output_size
        self.use_bias = use_bias
        
        # Initialize weights
        if isinstance(initializer, str):
            if initializer == 'xavier':
                init = XavierInitializer()
            elif initializer == 'he':
                init = HeInitializer()
            elif initializer == 'random':
                init = RandomInitializer()
            else:
                raise ValueError(f"Unknown initializer: {initializer}")
        else:
            init = initializer
        
        self.weights = init.initialize((input_size, output_size))
        self.bias = np.zeros((1, output_size)) if use_bias else None
        
        # Gradients (computed during backward pass)
        self.dW: Optional[np.ndarray] = None
        self.db: Optional[np.ndarray] = None
    
    def forward(self, input_data: np.ndarray) -> np.ndarray:
        """
        Forward pass: compute output = input @ weights + bias.
        
        Parameters
        ----------
        input_data : np.ndarray
            Input data of shape (batch_size, input_size).
        
        Returns
        -------
        np.ndarray
            Output of shape (batch_size, output_size).
        """
        self.input = input_data
        self.output = input_data @ self.weights
        
        if self.use_bias:
            self.output += self.bias
        
        return self.output
    
    def backward(self, output_gradient: np.ndarray, learning_rate: float = 0.01) -> np.ndarray:
        """
        Backward pass: compute gradients and update weights.
        
        Parameters
        ----------
        output_gradient : np.ndarray
            Gradient of loss w.r.t. output, shape (batch_size, output_size).
        learning_rate : float, optional
            Learning rate for weight updates. Default is 0.01.
            Note: When using an external optimizer, this parameter is ignored.
        
        Returns
        -------
        np.ndarray
            Gradient of loss w.r.t. input, shape (batch_size, input_size).
        
        Notes
        -----
        Given output = input @ W + b, the gradients are:
        - dW = input.T @ output_gradient
        - db = sum(output_gradient, axis=0)
        - dInput = output_gradient @ W.T
        """
        # Compute gradients
        # Note: We don't divide by batch_size here because the loss function
        # already returns a properly scaled gradient (averaged over batch)
        self.dW = self.input.T @ output_gradient
        
        if self.use_bias:
            self.db = np.sum(output_gradient, axis=0, keepdims=True)
        
        # Compute gradient w.r.t. input (for upstream layers)
        input_gradient = output_gradient @ self.weights.T
        
        return input_gradient
    
    def get_params(self) -> Dict[str, np.ndarray]:
        """
        Get trainable parameters.
        
        Returns
        -------
        dict
            Dictionary with 'weights' and optionally 'bias'.
        """
        params = {'weights': self.weights}
        if self.use_bias:
            params['bias'] = self.bias
        return params
    
    def set_params(self, params: Dict[str, np.ndarray]) -> None:
        """
        Set layer parameters.
        
        Parameters
        ----------
        params : dict
            Dictionary with 'weights' and optionally 'bias'.
        """
        if 'weights' in params:
            self.weights = params['weights']
        if 'bias' in params and self.use_bias:
            self.bias = params['bias']
    
    def get_gradients(self) -> Dict[str, np.ndarray]:
        """
        Get computed gradients.
        
        Returns
        -------
        dict
            Dictionary with 'weights' and optionally 'bias' gradients.
        """
        grads = {'weights': self.dW}
        if self.use_bias and self.db is not None:
            grads['bias'] = self.db
        return grads
    
    def count_params(self) -> int:
        """
        Count trainable parameters.
        
        Returns
        -------
        int
            Total number of trainable parameters.
        """
        total = self.weights.size
        if self.use_bias:
            total += self.bias.size
        return total
    
    def __repr__(self) -> str:
        """String representation of the layer."""
        bias_str = ", bias=True" if self.use_bias else ", bias=False"
        return f"Dense({self.input_size}, {self.output_size}{bias_str})"

