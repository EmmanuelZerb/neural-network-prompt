"""
Utility functions for neural network operations.

This module provides helper functions for data preprocessing,
gradient checking, and other common operations.
"""

import numpy as np
from typing import Tuple, Optional, Callable


def one_hot_encode(y: np.ndarray, num_classes: Optional[int] = None) -> np.ndarray:
    """
    Convert class labels to one-hot encoded vectors.
    
    Parameters
    ----------
    y : np.ndarray
        Class labels of shape (n_samples,) with integer values.
    num_classes : int, optional
        Number of classes. If None, inferred from data.
    
    Returns
    -------
    np.ndarray
        One-hot encoded array of shape (n_samples, num_classes).
    
    Examples
    --------
    >>> y = np.array([0, 1, 2, 1])
    >>> one_hot_encode(y)
    array([[1., 0., 0.],
           [0., 1., 0.],
           [0., 0., 1.],
           [0., 1., 0.]])
    """
    if num_classes is None:
        num_classes = int(np.max(y)) + 1
    
    n_samples = len(y)
    one_hot = np.zeros((n_samples, num_classes))
    one_hot[np.arange(n_samples), y.astype(int)] = 1
    return one_hot


def normalize(X: np.ndarray, axis: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Normalize data to zero mean and unit variance.
    
    Parameters
    ----------
    X : np.ndarray
        Data to normalize.
    axis : int, optional
        Axis along which to compute statistics. Default is 0.
    
    Returns
    -------
    tuple
        (normalized_X, mean, std)
    
    Examples
    --------
    >>> X = np.array([[1, 2], [3, 4], [5, 6]])
    >>> X_norm, mean, std = normalize(X)
    >>> np.allclose(X_norm.mean(axis=0), 0)
    True
    """
    mean = np.mean(X, axis=axis, keepdims=True)
    std = np.std(X, axis=axis, keepdims=True)
    std = np.where(std == 0, 1, std)  # Avoid division by zero
    return (X - mean) / std, mean.squeeze(), std.squeeze()


def min_max_scale(X: np.ndarray, feature_range: Tuple[float, float] = (0, 1)) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Scale data to a given range.
    
    Parameters
    ----------
    X : np.ndarray
        Data to scale.
    feature_range : tuple, optional
        Desired range (min, max). Default is (0, 1).
    
    Returns
    -------
    tuple
        (scaled_X, data_min, data_max)
    """
    data_min = np.min(X, axis=0, keepdims=True)
    data_max = np.max(X, axis=0, keepdims=True)
    
    # Avoid division by zero
    data_range = np.where(data_max - data_min == 0, 1, data_max - data_min)
    
    X_scaled = (X - data_min) / data_range
    X_scaled = X_scaled * (feature_range[1] - feature_range[0]) + feature_range[0]
    
    return X_scaled, data_min.squeeze(), data_max.squeeze()


def train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    shuffle: bool = True,
    random_state: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split data into train and test sets.
    
    Parameters
    ----------
    X : np.ndarray
        Input data.
    y : np.ndarray
        Target data.
    test_size : float, optional
        Fraction of data for testing. Default is 0.2.
    shuffle : bool, optional
        Whether to shuffle before splitting. Default is True.
    random_state : int, optional
        Random seed for reproducibility.
    
    Returns
    -------
    tuple
        (X_train, X_test, y_train, y_test)
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    n_samples = X.shape[0]
    indices = np.arange(n_samples)
    
    if shuffle:
        np.random.shuffle(indices)
    
    n_test = int(n_samples * test_size)
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]
    
    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]


def gradient_check(
    model,
    X: np.ndarray,
    y: np.ndarray,
    epsilon: float = 1e-7,
    tolerance: float = 1e-5,
    verbose: bool = True
) -> bool:
    """
    Check gradients using numerical differentiation.
    
    Compares analytical gradients from backpropagation with numerical
    gradients computed using finite differences:
    (f(x+ε) - f(x-ε)) / 2ε ≈ gradient
    
    Parameters
    ----------
    model : Sequential
        Model to check.
    X : np.ndarray
        Sample input data (use small batch for speed).
    y : np.ndarray
        Sample target data.
    epsilon : float, optional
        Step size for finite differences. Default is 1e-7.
    tolerance : float, optional
        Maximum allowed relative error. Default is 1e-5.
    verbose : bool, optional
        Whether to print results. Default is True.
    
    Returns
    -------
    bool
        True if all gradients pass the check.
    
    Examples
    --------
    >>> from nn import Sequential, Dense, ReLU, MSE, SGD
    >>> model = Sequential()
    >>> model.add(Dense(2, 3))
    >>> model.add(ReLU())
    >>> model.add(Dense(3, 1))
    >>> model.compile(SGD(), MSE())
    >>> X = np.random.randn(4, 2)
    >>> y = np.random.randn(4, 1)
    >>> gradient_check(model, X, y)
    True
    """
    # Forward and backward pass to compute analytical gradients
    y_pred = model.forward(X, training=True)
    loss_grad = model.loss.backward(y_pred, y)
    model.backward(loss_grad)
    
    # Store analytical gradients (must copy before modifying params)
    analytical_grads = {}
    for layer_idx, layer in enumerate(model.layers):
        grads = layer.get_gradients()
        if grads:
            analytical_grads[layer_idx] = {k: v.copy() for k, v in grads.items()}
    
    all_passed = True
    
    for layer_idx, layer in enumerate(model.layers):
        params = layer.get_params()
        
        if not params or layer_idx not in analytical_grads:
            continue
        
        for param_name, param in params.items():
            if param_name not in analytical_grads[layer_idx]:
                continue
            
            analytical_grad = analytical_grads[layer_idx][param_name]
            numerical_grad = np.zeros_like(param)
            
            # Compute numerical gradient for each parameter
            it = np.nditer(param, flags=['multi_index'])
            while not it.finished:
                idx = it.multi_index
                original_value = param[idx]
                
                # f(x + epsilon)
                param[idx] = original_value + epsilon
                y_pred_plus = model.forward(X, training=False)
                loss_plus = model.loss.forward(y_pred_plus, y)
                
                # f(x - epsilon)
                param[idx] = original_value - epsilon
                y_pred_minus = model.forward(X, training=False)
                loss_minus = model.loss.forward(y_pred_minus, y)
                
                # Numerical gradient
                numerical_grad[idx] = (loss_plus - loss_minus) / (2 * epsilon)
                
                # Restore original value
                param[idx] = original_value
                
                it.iternext()
            
            # Compute relative error
            diff = np.abs(analytical_grad - numerical_grad)
            norm = np.abs(analytical_grad) + np.abs(numerical_grad) + epsilon
            relative_error = diff / norm
            max_error = np.max(relative_error)
            
            passed = max_error < tolerance
            all_passed = all_passed and passed
            
            if verbose:
                status = "[PASS]" if passed else "[FAIL]"
                print(f"Layer {layer_idx} - {param_name}: max_error={max_error:.2e} {status}")
    
    if verbose:
        print(f"\nGradient check {'PASSED' if all_passed else 'FAILED'}")
    
    return all_passed


def shuffle_data(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Shuffle data while keeping X and y aligned.
    
    Parameters
    ----------
    X : np.ndarray
        Input data.
    y : np.ndarray
        Target data.
    
    Returns
    -------
    tuple
        (shuffled_X, shuffled_y)
    """
    indices = np.random.permutation(X.shape[0])
    return X[indices], y[indices]


def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute classification accuracy.
    
    Parameters
    ----------
    y_true : np.ndarray
        True labels (one-hot or class indices).
    y_pred : np.ndarray
        Predicted probabilities or labels.
    
    Returns
    -------
    float
        Accuracy as a fraction.
    """
    # Handle one-hot encoded labels
    if len(y_true.shape) > 1 and y_true.shape[-1] > 1:
        y_true = np.argmax(y_true, axis=-1)
    
    if len(y_pred.shape) > 1 and y_pred.shape[-1] > 1:
        y_pred = np.argmax(y_pred, axis=-1)
    elif len(y_pred.shape) > 1 and y_pred.shape[-1] == 1:
        y_pred = (y_pred > 0.5).astype(int).flatten()
        y_true = y_true.flatten()
    
    return np.mean(y_true == y_pred)


class LearningRateScheduler:
    """
    Learning rate scheduling strategies.
    
    Parameters
    ----------
    initial_lr : float
        Initial learning rate.
    strategy : str
        Scheduling strategy: 'step', 'exponential', 'cosine'.
    **kwargs
        Strategy-specific parameters.
    """
    
    def __init__(self, initial_lr: float, strategy: str = 'step', **kwargs):
        self.initial_lr = initial_lr
        self.strategy = strategy
        self.kwargs = kwargs
        self.current_lr = initial_lr
    
    def get_lr(self, epoch: int, total_epochs: int = None) -> float:
        """
        Get learning rate for given epoch.
        
        Parameters
        ----------
        epoch : int
            Current epoch (0-indexed).
        total_epochs : int, optional
            Total number of epochs (required for cosine).
        
        Returns
        -------
        float
            Learning rate for this epoch.
        """
        if self.strategy == 'step':
            # Step decay: lr = initial_lr * decay^(epoch // step_size)
            step_size = self.kwargs.get('step_size', 10)
            decay = self.kwargs.get('decay', 0.5)
            self.current_lr = self.initial_lr * (decay ** (epoch // step_size))
        
        elif self.strategy == 'exponential':
            # Exponential decay: lr = initial_lr * decay^epoch
            decay = self.kwargs.get('decay', 0.95)
            self.current_lr = self.initial_lr * (decay ** epoch)
        
        elif self.strategy == 'cosine':
            # Cosine annealing: lr = min_lr + 0.5 * (initial_lr - min_lr) * (1 + cos(pi * epoch / total_epochs))
            min_lr = self.kwargs.get('min_lr', 0)
            if total_epochs is None:
                raise ValueError("total_epochs required for cosine scheduling")
            self.current_lr = min_lr + 0.5 * (self.initial_lr - min_lr) * (1 + np.cos(np.pi * epoch / total_epochs))
        
        return self.current_lr


class EarlyStopping:
    """
    Early stopping to prevent overfitting.
    
    Parameters
    ----------
    patience : int
        Number of epochs to wait for improvement.
    min_delta : float
        Minimum change to qualify as improvement.
    mode : str
        'min' for loss, 'max' for accuracy.
    """
    
    def __init__(self, patience: int = 10, min_delta: float = 0, mode: str = 'min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_value = None
        self.counter = 0
        self.should_stop = False
    
    def __call__(self, value: float) -> bool:
        """
        Check if training should stop.
        
        Parameters
        ----------
        value : float
            Current metric value.
        
        Returns
        -------
        bool
            True if training should stop.
        """
        if self.best_value is None:
            self.best_value = value
            return False
        
        if self.mode == 'min':
            improved = value < self.best_value - self.min_delta
        else:
            improved = value > self.best_value + self.min_delta
        
        if improved:
            self.best_value = value
            self.counter = 0
        else:
            self.counter += 1
        
        if self.counter >= self.patience:
            self.should_stop = True
            return True
        
        return False

