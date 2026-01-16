"""
Adam (Adaptive Moment Estimation) optimizer.

Adam combines the best properties of AdaGrad and RMSprop, maintaining
per-parameter learning rates adapted based on first and second moments.

Reference:
    Kingma, D. P., & Ba, J. (2014). Adam: A method for stochastic optimization.
    arXiv preprint arXiv:1412.6980.
"""

import numpy as np
from typing import Dict, Optional
from nn.optimizers.base import Optimizer


class Adam(Optimizer):
    """
    Adam optimizer - Adaptive Moment Estimation.
    
    Maintains exponential moving averages of:
    - First moment (mean): m = β1 * m + (1 - β1) * g
    - Second moment (variance): v = β2 * v + (1 - β2) * g²
    
    Update with bias correction:
    - m_hat = m / (1 - β1^t)
    - v_hat = v / (1 - β2^t)
    - param = param - lr * m_hat / (sqrt(v_hat) + ε)
    
    Parameters
    ----------
    learning_rate : float, optional
        Learning rate. Default is 0.001.
    beta1 : float, optional
        Exponential decay rate for first moment. Default is 0.9.
    beta2 : float, optional
        Exponential decay rate for second moment. Default is 0.999.
    epsilon : float, optional
        Small constant for numerical stability. Default is 1e-8.
    
    Attributes
    ----------
    m : dict
        First moment estimates (means).
    v : dict
        Second moment estimates (variances).
    t : int
        Time step for bias correction.
    
    Examples
    --------
    >>> adam = Adam(learning_rate=0.001)
    >>> params = {'weights': np.ones((10, 5))}
    >>> grads = {'weights': np.ones((10, 5)) * 0.1}
    >>> adam.update(params, grads)
    """
    
    def __init__(
        self,
        learning_rate: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8
    ):
        """Initialize the Adam optimizer."""
        super().__init__(learning_rate=learning_rate, name="Adam")
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        
        # State for each layer
        self.m: Dict[int, Dict[str, np.ndarray]] = {}  # First moments
        self.v: Dict[int, Dict[str, np.ndarray]] = {}  # Second moments
        self.t: Dict[int, int] = {}  # Time steps
    
    def update(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray], layer_id: Optional[int] = None) -> None:
        """
        Update parameters using Adam.
        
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
        if layer_id not in self.m:
            self.m[layer_id] = {}
            self.v[layer_id] = {}
            self.t[layer_id] = 0
            for key in params:
                self.m[layer_id][key] = np.zeros_like(params[key])
                self.v[layer_id][key] = np.zeros_like(params[key])
        
        # Increment time step
        self.t[layer_id] += 1
        t = self.t[layer_id]
        
        for key in params:
            if key not in grads:
                continue
            
            g = grads[key]
            
            # Update biased first moment estimate
            self.m[layer_id][key] = self.beta1 * self.m[layer_id][key] + (1 - self.beta1) * g
            
            # Update biased second moment estimate
            self.v[layer_id][key] = self.beta2 * self.v[layer_id][key] + (1 - self.beta2) * (g ** 2)
            
            # Compute bias-corrected estimates
            m_hat = self.m[layer_id][key] / (1 - self.beta1 ** t)
            v_hat = self.v[layer_id][key] / (1 - self.beta2 ** t)
            
            # Update parameters
            params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + self.epsilon)
    
    def get_config(self) -> Dict:
        """Get optimizer configuration."""
        config = super().get_config()
        config.update({
            "beta1": self.beta1,
            "beta2": self.beta2,
            "epsilon": self.epsilon
        })
        return config
    
    def __repr__(self) -> str:
        """String representation."""
        return f"Adam(lr={self.lr}, beta1={self.beta1}, beta2={self.beta2})"

