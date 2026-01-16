"""
Cross-Entropy loss functions.

This module provides Binary and Categorical Cross-Entropy losses,
commonly used for classification problems.
"""

import numpy as np
from nn.losses.base import Loss


class BinaryCrossEntropy(Loss):
    """
    Binary Cross-Entropy loss: L = -mean(y*log(p) + (1-y)*log(1-p))
    
    Used for binary classification problems.
    
    Properties:
    - Expects predictions in range (0, 1), typically from sigmoid
    - Penalizes confident wrong predictions heavily
    - Gradient pushes predictions toward correct class
    
    Parameters
    ----------
    epsilon : float, optional
        Small constant for numerical stability (prevents log(0)).
        Default is 1e-15.
    
    Examples
    --------
    >>> bce = BinaryCrossEntropy()
    >>> y_pred = np.array([[0.9], [0.1], [0.8]])
    >>> y_true = np.array([[1.0], [0.0], [1.0]])
    >>> bce.forward(y_pred, y_true)  # Should be low
    0.1053...
    """
    
    def __init__(self, epsilon: float = 1e-15):
        """Initialize the Binary Cross-Entropy loss."""
        super().__init__(name="BinaryCrossEntropy")
        self.epsilon = epsilon
    
    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """
        Compute the binary cross-entropy loss.
        
        Parameters
        ----------
        y_pred : np.ndarray
            Predicted probabilities in range (0, 1).
        y_true : np.ndarray
            Binary ground truth labels (0 or 1).
        
        Returns
        -------
        float
            Binary cross-entropy loss.
        """
        # Clip predictions to avoid log(0)
        y_pred_clipped = np.clip(y_pred, self.epsilon, 1 - self.epsilon)
        
        # BCE = -mean(y*log(p) + (1-y)*log(1-p))
        loss = -np.mean(
            y_true * np.log(y_pred_clipped) + 
            (1 - y_true) * np.log(1 - y_pred_clipped)
        )
        return loss
    
    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        """
        Compute the gradient of BCE w.r.t. predictions.
        
        The gradient is: dL/dp = (-y/p + (1-y)/(1-p)) / n
        
        Parameters
        ----------
        y_pred : np.ndarray
            Predicted probabilities.
        y_true : np.ndarray
            Binary ground truth labels.
        
        Returns
        -------
        np.ndarray
            Gradient dL/dy_pred.
        """
        # Clip to avoid division by zero
        y_pred_clipped = np.clip(y_pred, self.epsilon, 1 - self.epsilon)
        
        n = y_pred.shape[0]
        gradient = (-y_true / y_pred_clipped + (1 - y_true) / (1 - y_pred_clipped)) / n
        return gradient
    
    def __repr__(self) -> str:
        """String representation."""
        return "BinaryCrossEntropy()"


class CategoricalCrossEntropy(Loss):
    """
    Categorical Cross-Entropy loss: L = -sum(y_true * log(y_pred))
    
    Used for multi-class classification problems.
    
    Properties:
    - Expects predictions to sum to 1 (from softmax)
    - y_true should be one-hot encoded
    - Commonly used with softmax output layer
    
    Parameters
    ----------
    epsilon : float, optional
        Small constant for numerical stability (prevents log(0)).
        Default is 1e-15.
    from_logits : bool, optional
        If True, applies softmax to y_pred before computing loss.
        Default is False.
    
    Examples
    --------
    >>> cce = CategoricalCrossEntropy()
    >>> y_pred = np.array([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1]])
    >>> y_true = np.array([[1, 0, 0], [0, 1, 0]])
    >>> cce.forward(y_pred, y_true)  # Should be low
    0.1625...
    """
    
    def __init__(self, epsilon: float = 1e-15, from_logits: bool = False):
        """Initialize the Categorical Cross-Entropy loss."""
        super().__init__(name="CategoricalCrossEntropy")
        self.epsilon = epsilon
        self.from_logits = from_logits
    
    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """Apply softmax for numerical stability."""
        shifted = x - np.max(x, axis=-1, keepdims=True)
        exp_values = np.exp(shifted)
        return exp_values / np.sum(exp_values, axis=-1, keepdims=True)
    
    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """
        Compute the categorical cross-entropy loss.
        
        Parameters
        ----------
        y_pred : np.ndarray
            Predicted probabilities of shape (batch_size, num_classes).
            Should sum to 1 along last axis (or logits if from_logits=True).
        y_true : np.ndarray
            One-hot encoded ground truth of same shape.
        
        Returns
        -------
        float
            Categorical cross-entropy loss.
        """
        if self.from_logits:
            y_pred = self._softmax(y_pred)
        
        # Clip predictions to avoid log(0)
        y_pred_clipped = np.clip(y_pred, self.epsilon, 1 - self.epsilon)
        
        # CCE = -mean(sum(y_true * log(y_pred), axis=1))
        loss = -np.mean(np.sum(y_true * np.log(y_pred_clipped), axis=-1))
        return loss
    
    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        """
        Compute the gradient of CCE w.r.t. predictions.
        
        When used with softmax, the combined gradient simplifies to:
        dL/dz = y_pred - y_true (where z is the softmax input)
        
        For the softmax output itself:
        dL/dp = -y_true / p
        
        Parameters
        ----------
        y_pred : np.ndarray
            Predicted probabilities (after softmax).
        y_true : np.ndarray
            One-hot encoded ground truth.
        
        Returns
        -------
        np.ndarray
            Gradient dL/dy_pred.
        
        Notes
        -----
        When this loss is used with a Softmax layer, the gradient through
        both layers simplifies to (y_pred - y_true) / batch_size. The
        model's backward pass will compute this automatically when both
        gradients are multiplied.
        """
        if self.from_logits:
            # If from_logits, gradient is simply (softmax(y_pred) - y_true)
            y_pred_softmax = self._softmax(y_pred)
            return (y_pred_softmax - y_true) / y_pred.shape[0]
        
        # Clip to avoid division by zero
        y_pred_clipped = np.clip(y_pred, self.epsilon, 1 - self.epsilon)
        
        # Gradient: -y_true / y_pred
        batch_size = y_pred.shape[0]
        gradient = -y_true / y_pred_clipped / batch_size
        return gradient
    
    def __repr__(self) -> str:
        """String representation."""
        return f"CategoricalCrossEntropy(from_logits={self.from_logits})"

