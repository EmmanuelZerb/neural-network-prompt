"""
Stochastic Gradient Descent (SGD) optimizer.

SGD is the foundational optimization algorithm for neural networks.
This implementation includes optional momentum and Nesterov acceleration.
"""

import numpy as np
from typing import Dict, Optional
from nn.optimizers.base import Optimizer


class SGD(Optimizer):
    """
    Stochastic Gradient Descent optimizer with optional momentum.
    
    Update rule:
    - Vanilla SGD: W = W - lr * dW
    - With momentum: v = momentum * v - lr * dW; W = W + v
    - With Nesterov: v = momentum * v - lr * dW(W + momentum * v); W = W + v
    
    Parameters
    ----------
    learning_rate : float, optional
        Learning rate. Default is 0.01.
    momentum : float, optional
        Momentum factor. Default is 0 (no momentum).
        Typical values: 0.9, 0.99
    nesterov : bool, optional
        Whether to use Nesterov accelerated gradient. Default is False.
    
    Attributes
    ----------
    velocities : dict
        Velocity terms for momentum, keyed by layer id.
    
    Examples
    --------
    >>> sgd = SGD(learning_rate=0.01, momentum=0.9)
    >>> params = {'weights': np.ones((10, 5))}
    >>> grads = {'weights': np.ones((10, 5)) * 0.1}
    >>> sgd.update(params, grads)
    >>> params['weights'].mean()  # Should be less than 1
    """
    
    def __init__(
        self,
        learning_rate: float = 0.01,
        momentum: float = 0.0,
        nesterov: bool = False
    ):
        """Initialize the SGD optimizer."""
        super().__init__(learning_rate=learning_rate, name="SGD")
        self.momentum = momentum
        self.nesterov = nesterov
        self.velocities: Dict[int, Dict[str, np.ndarray]] = {}
    
    def update(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray], layer_id: Optional[int] = None) -> None:
        """
        Update parameters using SGD.
        
        Parameters
        ----------
        params : dict
            Dictionary of parameter names to parameter arrays.
            Modified in-place.
        grads : dict
            Dictionary of parameter names to gradient arrays.
        layer_id : int, optional
            Unique identifier for the layer (used for momentum state).
            If None, uses id(params).
        """
        if layer_id is None:
            layer_id = id(params)
        
        # Initialize velocities if needed
        if layer_id not in self.velocities:
            self.velocities[layer_id] = {}
            for key in params:
                self.velocities[layer_id][key] = np.zeros_like(params[key])
        
        for key in params:
            if key not in grads:
                continue
            
            if self.momentum > 0:
                # Momentum update
                v = self.velocities[layer_id][key]
                
                if self.nesterov:
                    # Nesterov accelerated gradient
                    # v_new = momentum * v - lr * grad
                    # param = param + momentum * v_new - lr * grad
                    v_prev = v.copy()
                    v[:] = self.momentum * v - self.lr * grads[key]
                    params[key] += -self.momentum * v_prev + (1 + self.momentum) * v
                else:
                    # Standard momentum
                    # v = momentum * v - lr * grad
                    # param = param + v
                    v[:] = self.momentum * v - self.lr * grads[key]
                    params[key] += v
            else:
                # Vanilla SGD
                params[key] -= self.lr * grads[key]
    
    def get_config(self) -> Dict:
        """Get optimizer configuration."""
        config = super().get_config()
        config.update({
            "momentum": self.momentum,
            "nesterov": self.nesterov
        })
        return config
    
    def __repr__(self) -> str:
        """String representation."""
        if self.momentum > 0:
            nesterov_str = ", nesterov=True" if self.nesterov else ""
            return f"SGD(lr={self.lr}, momentum={self.momentum}{nesterov_str})"
        return f"SGD(lr={self.lr})"

