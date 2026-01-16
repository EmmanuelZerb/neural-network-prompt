"""
RMSprop (Root Mean Square Propagation) optimizer.

RMSprop adapts the learning rate for each parameter by dividing by a
running average of recent gradient magnitudes.

Reference:
    Hinton, G., Srivastava, N., & Swersky, K. (2012). Neural networks for
    machine learning lecture 6a overview of mini-batch gradient descent.
"""

import numpy as np
from typing import Dict, Optional
from nn.optimizers.base import Optimizer


class RMSprop(Optimizer):
    """
    RMSprop optimizer - Root Mean Square Propagation.
    
    Maintains exponential moving average of squared gradients:
    - v = decay * v + (1 - decay) * g²
    - param = param - lr * g / (sqrt(v) + ε)
    
    Parameters
    ----------
    learning_rate : float, optional
        Learning rate. Default is 0.001.
    decay : float, optional
        Decay rate for moving average (also called rho). Default is 0.9.
    epsilon : float, optional
        Small constant for numerical stability. Default is 1e-8.
    
    Attributes
    ----------
    v : dict
        Moving average of squared gradients.
    
    Examples
    --------
    >>> rmsprop = RMSprop(learning_rate=0.001, decay=0.9)
    >>> params = {'weights': np.ones((10, 5))}
    >>> grads = {'weights': np.ones((10, 5)) * 0.1}
    >>> rmsprop.update(params, grads)
    """
    
    def __init__(
        self,
        learning_rate: float = 0.001,
        decay: float = 0.9,
        epsilon: float = 1e-8
    ):
        """Initialize the RMSprop optimizer."""
        super().__init__(learning_rate=learning_rate, name="RMSprop")
        self.decay = decay
        self.epsilon = epsilon
        
        # State for each layer
        self.v: Dict[int, Dict[str, np.ndarray]] = {}  # Moving average of squared gradients
    
    def update(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray], layer_id: Optional[int] = None) -> None:
        """
        Update parameters using RMSprop.
        
        Parameters
        ----------
        params : dict
            Dictionary of parameter names to parameter arrays.
            Modified in-place.
        grads : dict
            Dictionary of parameter names to gradient arrays.
        layer_id : int, optional
            Unique identifier for the layer (used for optimizer state).
            If None, uses id(params).
        """
        if layer_id is None:
            layer_id = id(params)
        
        # Initialize state if needed
        if layer_id not in self.v:
            self.v[layer_id] = {}
            for key in params:
                self.v[layer_id][key] = np.zeros_like(params[key])
        
        for key in params:
            if key not in grads:
                continue
            
            g = grads[key]
            
            # Update moving average of squared gradients
            self.v[layer_id][key] = self.decay * self.v[layer_id][key] + (1 - self.decay) * (g ** 2)
            
            # Update parameters
            params[key] -= self.lr * g / (np.sqrt(self.v[layer_id][key]) + self.epsilon)
    
    def get_config(self) -> Dict:
        """Get optimizer configuration."""
        config = super().get_config()
        config.update({
            "decay": self.decay,
            "epsilon": self.epsilon
        })
        return config
    
    def __repr__(self) -> str:
        """String representation."""
        return f"RMSprop(lr={self.lr}, decay={self.decay})"

