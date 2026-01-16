"""
Sequential Model - A linear stack of layers.

This module provides the main model class for building and training
neural networks by stacking layers sequentially.
"""

import numpy as np
from typing import List, Optional, Dict, Tuple, Any
from nn.layers.base import Layer
from nn.losses.base import Loss
from nn.optimizers.base import Optimizer


class Sequential:
    """
    Sequential model - a linear stack of layers.
    
    The Sequential model allows building neural networks by adding layers
    one by one. It handles forward pass, backward pass, and training loop.
    
    Attributes
    ----------
    layers : list
        List of layers in the model.
    optimizer : Optimizer
        Optimizer for parameter updates.
    loss : Loss
        Loss function for training.
    
    Examples
    --------
    >>> from nn import Sequential, Dense, ReLU, Sigmoid
    >>> from nn import Adam, BinaryCrossEntropy
    >>> 
    >>> model = Sequential()
    >>> model.add(Dense(2, 4))
    >>> model.add(ReLU())
    >>> model.add(Dense(4, 1))
    >>> model.add(Sigmoid())
    >>> 
    >>> model.compile(optimizer=Adam(lr=0.01), loss=BinaryCrossEntropy())
    >>> history = model.fit(X_train, y_train, epochs=100)
    """
    
    def __init__(self):
        """Initialize an empty Sequential model."""
        self.layers: List[Layer] = []
        self.optimizer: Optional[Optimizer] = None
        self.loss: Optional[Loss] = None
        self._compiled = False
    
    def add(self, layer: Layer) -> 'Sequential':
        """
        Add a layer to the model.
        
        Parameters
        ----------
        layer : Layer
            Layer to add.
        
        Returns
        -------
        Sequential
            Self, for method chaining.
        """
        self.layers.append(layer)
        return self
    
    def compile(self, optimizer: Optimizer, loss: Loss) -> None:
        """
        Configure the model for training.
        
        Parameters
        ----------
        optimizer : Optimizer
            Optimizer for parameter updates.
        loss : Loss
            Loss function for training.
        """
        self.optimizer = optimizer
        self.loss = loss
        self._compiled = True
    
    def forward(self, X: np.ndarray, training: bool = True) -> np.ndarray:
        """
        Forward pass through all layers.
        
        Parameters
        ----------
        X : np.ndarray
            Input data.
        training : bool, optional
            Whether in training mode. Default is True.
        
        Returns
        -------
        np.ndarray
            Output of the model.
        """
        output = X
        for layer in self.layers:
            layer.set_training(training)
            output = layer.forward(output)
        return output
    
    def backward(self, output_gradient: np.ndarray) -> None:
        """
        Backward pass through all layers.
        
        Parameters
        ----------
        output_gradient : np.ndarray
            Gradient from the loss function.
        """
        grad = output_gradient
        for layer in reversed(self.layers):
            grad = layer.backward(grad, learning_rate=self.optimizer.lr)
    
    def _update_params(self) -> None:
        """Update parameters using the optimizer."""
        for i, layer in enumerate(self.layers):
            if layer.trainable and layer.get_params():
                params = layer.get_params()
                grads = layer.get_gradients()
                self.optimizer.update(params, grads, layer_id=i)
                layer.set_params(params)
    
    def _create_batches(self, X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool = True) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Create mini-batches from data.
        
        Parameters
        ----------
        X : np.ndarray
            Input data.
        y : np.ndarray
            Target data.
        batch_size : int
            Size of each batch.
        shuffle : bool, optional
            Whether to shuffle data. Default is True.
        
        Returns
        -------
        list
            List of (X_batch, y_batch) tuples.
        """
        n_samples = X.shape[0]
        indices = np.arange(n_samples)
        
        if shuffle:
            np.random.shuffle(indices)
        
        batches = []
        for start_idx in range(0, n_samples, batch_size):
            end_idx = min(start_idx + batch_size, n_samples)
            batch_indices = indices[start_idx:end_idx]
            batches.append((X[batch_indices], y[batch_indices]))
        
        return batches
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 100,
        batch_size: Optional[int] = None,
        validation_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        verbose: bool = True,
        shuffle: bool = True
    ) -> Dict[str, List[float]]:
        """
        Train the model.
        
        Parameters
        ----------
        X : np.ndarray
            Training input data.
        y : np.ndarray
            Training target data.
        epochs : int, optional
            Number of training epochs. Default is 100.
        batch_size : int, optional
            Size of mini-batches. If None, uses full batch.
        validation_data : tuple, optional
            (X_val, y_val) for validation during training.
        verbose : bool, optional
            Whether to print progress. Default is True.
        shuffle : bool, optional
            Whether to shuffle data each epoch. Default is True.
        
        Returns
        -------
        dict
            Training history with 'loss', 'accuracy', and validation metrics.
        """
        if not self._compiled:
            raise RuntimeError("Model must be compiled before training. Call model.compile()")
        
        if batch_size is None:
            batch_size = X.shape[0]
        
        history = {
            'loss': [],
            'accuracy': []
        }
        if validation_data is not None:
            history['val_loss'] = []
            history['val_accuracy'] = []
        
        n_samples = X.shape[0]
        n_batches = (n_samples + batch_size - 1) // batch_size
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            epoch_correct = 0
            
            # Create batches
            batches = self._create_batches(X, y, batch_size, shuffle=shuffle)
            
            for X_batch, y_batch in batches:
                # Forward pass
                y_pred = self.forward(X_batch, training=True)
                
                # Compute loss
                batch_loss = self.loss.forward(y_pred, y_batch)
                epoch_loss += batch_loss * X_batch.shape[0]
                
                # Compute accuracy (for classification)
                epoch_correct += self._compute_correct(y_pred, y_batch)
                
                # Backward pass
                loss_gradient = self.loss.backward(y_pred, y_batch)
                self.backward(loss_gradient)
                
                # Update parameters
                self._update_params()
            
            # Compute epoch metrics
            epoch_loss /= n_samples
            epoch_accuracy = epoch_correct / n_samples
            history['loss'].append(epoch_loss)
            history['accuracy'].append(epoch_accuracy)
            
            # Validation
            if validation_data is not None:
                val_loss, val_accuracy = self.evaluate(validation_data[0], validation_data[1])
                history['val_loss'].append(val_loss)
                history['val_accuracy'].append(val_accuracy)
            
            # Print progress
            if verbose and (epoch % max(1, epochs // 20) == 0 or epoch == epochs - 1):
                msg = f"Epoch {epoch + 1}/{epochs} - loss: {epoch_loss:.4f} - accuracy: {epoch_accuracy:.4f}"
                if validation_data is not None:
                    msg += f" - val_loss: {history['val_loss'][-1]:.4f} - val_accuracy: {history['val_accuracy'][-1]:.4f}"
                print(msg)
        
        return history
    
    def _compute_correct(self, y_pred: np.ndarray, y_true: np.ndarray) -> int:
        """
        Compute number of correct predictions.
        
        Handles both binary and multi-class classification.
        """
        if y_pred.shape[-1] == 1:
            # Binary classification
            predictions = (y_pred > 0.5).astype(int)
            return np.sum(predictions == y_true)
        else:
            # Multi-class classification
            pred_classes = np.argmax(y_pred, axis=-1)
            true_classes = np.argmax(y_true, axis=-1)
            return np.sum(pred_classes == true_classes)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Generate predictions for input data.
        
        Parameters
        ----------
        X : np.ndarray
            Input data.
        
        Returns
        -------
        np.ndarray
            Model predictions.
        """
        return self.forward(X, training=False)
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
        """
        Evaluate the model on test data.
        
        Parameters
        ----------
        X : np.ndarray
            Test input data.
        y : np.ndarray
            Test target data.
        
        Returns
        -------
        tuple
            (loss, accuracy)
        """
        y_pred = self.predict(X)
        loss = self.loss.forward(y_pred, y)
        correct = self._compute_correct(y_pred, y)
        accuracy = correct / X.shape[0]
        return loss, accuracy
    
    def save(self, filepath: str) -> None:
        """
        Save model weights to a file.
        
        Parameters
        ----------
        filepath : str
            Path to save the weights (.npz format).
        """
        weights = {}
        for i, layer in enumerate(self.layers):
            params = layer.get_params()
            for name, value in params.items():
                weights[f"layer_{i}_{name}"] = value
        
        np.savez(filepath, **weights)
        print(f"Model saved to {filepath}")
    
    def load(self, filepath: str) -> None:
        """
        Load model weights from a file.
        
        Parameters
        ----------
        filepath : str
            Path to the weights file (.npz format).
        """
        data = np.load(filepath)
        
        for i, layer in enumerate(self.layers):
            params = {}
            for name in layer.get_params().keys():
                key = f"layer_{i}_{name}"
                if key in data:
                    params[name] = data[key]
            if params:
                layer.set_params(params)
        
        print(f"Model loaded from {filepath}")
    
    def summary(self) -> None:
        """Print a summary of the model architecture."""
        print("=" * 60)
        print("Model Summary")
        print("=" * 60)
        
        total_params = 0
        trainable_params = 0
        
        for i, layer in enumerate(self.layers):
            n_params = layer.count_params()
            total_params += n_params
            if layer.trainable:
                trainable_params += n_params
            
            print(f"Layer {i + 1}: {layer}")
            if n_params > 0:
                print(f"         Parameters: {n_params:,}")
        
        print("=" * 60)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Non-trainable parameters: {total_params - trainable_params:,}")
        print("=" * 60)
    
    def __repr__(self) -> str:
        """String representation of the model."""
        layers_str = ", ".join([str(layer) for layer in self.layers])
        return f"Sequential([{layers_str}])"

