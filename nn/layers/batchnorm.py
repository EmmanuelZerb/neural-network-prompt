"""
Batch Normalization Layer implementation.

This module provides batch normalization, which normalizes the activations
of each layer to have zero mean and unit variance, then scales and shifts.

Reference:
    Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep
    network training by reducing internal covariate shift. ICML.
"""

import numpy as np
from typing import Dict, Optional
from nn.layers.base import Layer


class BatchNorm(Layer):
    """
    Batch Normalization layer.
    
    Normalizes inputs across the batch dimension:
    output = gamma * (input - mean) / sqrt(var + epsilon) + beta
    
    During training, uses batch statistics.
    During inference, uses running (exponential moving) averages.
    
    Parameters
    ----------
    num_features : int, optional
        Number of features (channels). If None, inferred from first forward pass.
    epsilon : float, optional
        Small constant for numerical stability. Default is 1e-5.
    momentum : float, optional
        Momentum for running statistics update. Default is 0.1.
        running_stat = (1 - momentum) * running_stat + momentum * batch_stat
    name : str, optional
        Name for the layer.
    
    Attributes
    ----------
    gamma : np.ndarray
        Learnable scale parameter.
    beta : np.ndarray
        Learnable shift parameter.
    running_mean : np.ndarray
        Running mean for inference.
    running_var : np.ndarray
        Running variance for inference.
    
    Examples
    --------
    >>> bn = BatchNorm()
    >>> x = np.random.randn(32, 100)
    >>> output = bn.forward(x)
    >>> output.shape
    (32, 100)
    """
    
    def __init__(
        self,
        num_features: Optional[int] = None,
        epsilon: float = 1e-5,
        momentum: float = 0.1,
        name: Optional[str] = None
    ):
        """Initialize the BatchNorm layer."""
        super().__init__(name=name or "BatchNorm")
        
        self.num_features = num_features
        self.epsilon = epsilon
        self.momentum = momentum
        
        # Parameters (initialized on first forward if num_features not provided)
        self.gamma: Optional[np.ndarray] = None  # Scale
        self.beta: Optional[np.ndarray] = None   # Shift
        
        # Running statistics for inference
        self.running_mean: Optional[np.ndarray] = None
        self.running_var: Optional[np.ndarray] = None
        
        # Gradients
        self.dgamma: Optional[np.ndarray] = None
        self.dbeta: Optional[np.ndarray] = None
        
        # Cache for backward pass
        self._cache: Dict = {}
        
        # Initialize if num_features provided
        if num_features is not None:
            self._initialize_params(num_features)
    
    def _initialize_params(self, num_features: int) -> None:
        """Initialize parameters for given number of features."""
        self.num_features = num_features
        self.gamma = np.ones((1, num_features))
        self.beta = np.zeros((1, num_features))
        self.running_mean = np.zeros((1, num_features))
        self.running_var = np.ones((1, num_features))
    
    def forward(self, input_data: np.ndarray) -> np.ndarray:
        """
        Forward pass: normalize, scale, and shift.
        
        Parameters
        ----------
        input_data : np.ndarray
            Input data of shape (batch_size, num_features).
        
        Returns
        -------
        np.ndarray
            Normalized output of same shape as input.
        """
        self.input = input_data
        
        # Initialize parameters if not done
        if self.gamma is None:
            self._initialize_params(input_data.shape[1])
        
        if self.training:
            # Compute batch statistics
            batch_mean = np.mean(input_data, axis=0, keepdims=True)
            batch_var = np.var(input_data, axis=0, keepdims=True)
            
            # Normalize
            x_norm = (input_data - batch_mean) / np.sqrt(batch_var + self.epsilon)
            
            # Scale and shift
            self.output = self.gamma * x_norm + self.beta
            
            # Update running statistics
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * batch_mean
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * batch_var
            
            # Cache for backward pass
            self._cache = {
                'x_norm': x_norm,
                'mean': batch_mean,
                'var': batch_var,
                'std': np.sqrt(batch_var + self.epsilon)
            }
        else:
            # Use running statistics for inference
            x_norm = (input_data - self.running_mean) / np.sqrt(self.running_var + self.epsilon)
            self.output = self.gamma * x_norm + self.beta
        
        return self.output
    
    def backward(self, output_gradient: np.ndarray, learning_rate: float = 0.01) -> np.ndarray:
        """
        Backward pass: compute gradients for gamma, beta, and input.
        
        Parameters
        ----------
        output_gradient : np.ndarray
            Gradient of loss w.r.t. output.
        learning_rate : float, optional
            Learning rate (not used directly, optimizer handles updates).
        
        Returns
        -------
        np.ndarray
            Gradient of loss w.r.t. input.
        """
        batch_size = self.input.shape[0]
        x_norm = self._cache['x_norm']
        std = self._cache['std']
        
        # Gradients for gamma and beta
        self.dgamma = np.sum(output_gradient * x_norm, axis=0, keepdims=True)
        self.dbeta = np.sum(output_gradient, axis=0, keepdims=True)
        
        # Gradient w.r.t. normalized input
        dx_norm = output_gradient * self.gamma
        
        # Gradient w.r.t. variance
        dvar = np.sum(dx_norm * (self.input - self._cache['mean']) * -0.5 * (std ** -3), axis=0, keepdims=True)
        
        # Gradient w.r.t. mean
        dmean = np.sum(dx_norm * -1 / std, axis=0, keepdims=True) + dvar * np.sum(-2 * (self.input - self._cache['mean']), axis=0, keepdims=True) / batch_size
        
        # Gradient w.r.t. input
        input_gradient = dx_norm / std + dvar * 2 * (self.input - self._cache['mean']) / batch_size + dmean / batch_size
        
        return input_gradient
    
    def get_params(self) -> Dict[str, np.ndarray]:
        """Get trainable parameters."""
        if self.gamma is None:
            return {}
        return {
            'gamma': self.gamma,
            'beta': self.beta
        }
    
    def set_params(self, params: Dict[str, np.ndarray]) -> None:
        """Set layer parameters."""
        if 'gamma' in params:
            self.gamma = params['gamma']
        if 'beta' in params:
            self.beta = params['beta']
    
    def get_gradients(self) -> Dict[str, np.ndarray]:
        """Get computed gradients."""
        grads = {}
        if self.dgamma is not None:
            grads['gamma'] = self.dgamma
        if self.dbeta is not None:
            grads['beta'] = self.dbeta
        return grads
    
    def __repr__(self) -> str:
        """String representation of the layer."""
        return f"BatchNorm(eps={self.epsilon}, momentum={self.momentum})"

