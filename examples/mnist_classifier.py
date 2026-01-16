"""
MNIST Classifier - Handwritten digit recognition.

This example demonstrates how to build and train a neural network
to classify handwritten digits from the MNIST dataset.

MNIST dataset:
- 60,000 training images
- 10,000 test images
- 28x28 grayscale images (784 pixels)
- 10 classes (digits 0-9)
"""

import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nn import Sequential, Dense, ReLU, Softmax, LeakyReLU
from nn.layers import Dropout, BatchNorm
from nn import Adam, CategoricalCrossEntropy
from nn.utils import one_hot_encode, normalize, train_test_split


def load_mnist():
    """
    Load MNIST dataset.
    
    Tries to load from sklearn, falls back to generating synthetic data.
    
    Returns
    -------
    tuple
        (X_train, X_test, y_train, y_test)
    """
    try:
        from sklearn.datasets import fetch_openml
        print("Loading MNIST from sklearn...")
        mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')
        X, y = mnist.data, mnist.target.astype(int)
        
        # Normalize to [0, 1]
        X = X / 255.0
        
        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # One-hot encode
        y_train = one_hot_encode(y_train, 10)
        y_test = one_hot_encode(y_test, 10)
        
        print(f"Loaded {X_train.shape[0]} training and {X_test.shape[0]} test samples")
        return X_train, X_test, y_train, y_test
        
    except ImportError:
        print("sklearn not available. Generating synthetic MNIST-like data...")
        return generate_synthetic_mnist()


def generate_synthetic_mnist(n_train: int = 5000, n_test: int = 1000):
    """
    Generate synthetic MNIST-like data for testing.
    
    Creates simple patterns for each digit class.
    """
    np.random.seed(42)
    
    def generate_digit_pattern(digit: int, n_samples: int) -> np.ndarray:
        """Generate simple patterns for a digit."""
        patterns = np.random.randn(n_samples, 784) * 0.1
        
        # Add digit-specific patterns
        if digit == 0:
            # Circle-like pattern
            for i in range(n_samples):
                for r in range(8, 20):
                    for c in range(8, 20):
                        if 8 <= ((r-14)**2 + (c-14)**2)**0.5 <= 12:
                            patterns[i, r*28 + c] += 0.8
        elif digit == 1:
            # Vertical line
            for i in range(n_samples):
                patterns[i, 5*28+14:23*28+14:28] += 0.8
        else:
            # Random patterns for other digits
            center_row = 14 + (digit % 3) * 2
            center_col = 14 + (digit // 3) * 2
            for i in range(n_samples):
                for dr in range(-6, 7):
                    for dc in range(-6, 7):
                        r, c = center_row + dr, center_col + dc
                        if 0 <= r < 28 and 0 <= c < 28:
                            patterns[i, r*28 + c] += 0.5 * np.exp(-(dr**2 + dc**2) / 10)
        
        patterns = np.clip(patterns, 0, 1)
        return patterns
    
    # Generate data
    X_train_list, y_train_list = [], []
    X_test_list, y_test_list = [], []
    
    for digit in range(10):
        X_train_list.append(generate_digit_pattern(digit, n_train // 10))
        y_train_list.extend([digit] * (n_train // 10))
        X_test_list.append(generate_digit_pattern(digit, n_test // 10))
        y_test_list.extend([digit] * (n_test // 10))
    
    X_train = np.vstack(X_train_list)
    y_train = one_hot_encode(np.array(y_train_list), 10)
    X_test = np.vstack(X_test_list)
    y_test = one_hot_encode(np.array(y_test_list), 10)
    
    # Shuffle
    train_idx = np.random.permutation(len(X_train))
    test_idx = np.random.permutation(len(X_test))
    
    return X_train[train_idx], X_test[test_idx], y_train[train_idx], y_test[test_idx]


def build_simple_model():
    """Build a simple MLP for MNIST."""
    model = Sequential()
    model.add(Dense(784, 128, initializer='he'))
    model.add(ReLU())
    model.add(Dense(128, 64, initializer='he'))
    model.add(ReLU())
    model.add(Dense(64, 10, initializer='xavier'))
    model.add(Softmax())
    return model


def build_advanced_model():
    """Build an advanced MLP with BatchNorm and Dropout."""
    model = Sequential()
    
    # First hidden layer
    model.add(Dense(784, 256, initializer='he'))
    model.add(BatchNorm())
    model.add(ReLU())
    model.add(Dropout(0.3))
    
    # Second hidden layer
    model.add(Dense(256, 128, initializer='he'))
    model.add(BatchNorm())
    model.add(ReLU())
    model.add(Dropout(0.3))
    
    # Third hidden layer
    model.add(Dense(128, 64, initializer='he'))
    model.add(BatchNorm())
    model.add(ReLU())
    model.add(Dropout(0.2))
    
    # Output layer
    model.add(Dense(64, 10, initializer='xavier'))
    model.add(Softmax())
    
    return model


def train_mnist(
    model_type: str = 'simple',
    epochs: int = 20,
    batch_size: int = 32,
    learning_rate: float = 0.001
):
    """
    Train MNIST classifier.
    
    Parameters
    ----------
    model_type : str
        'simple' or 'advanced'
    epochs : int
        Number of training epochs.
    batch_size : int
        Mini-batch size.
    learning_rate : float
        Learning rate.
    
    Returns
    -------
    tuple
        (model, history)
    """
    print("=" * 60)
    print("MNIST Classifier - Neural Network from Scratch")
    print("=" * 60)
    
    # Load data
    X_train, X_test, y_train, y_test = load_mnist()
    
    # Use subset for faster training
    subset_size = min(10000, len(X_train))
    X_train = X_train[:subset_size]
    y_train = y_train[:subset_size]
    
    print(f"\nUsing {len(X_train)} training samples")
    print(f"Input shape: {X_train.shape[1]}")
    print(f"Number of classes: {y_train.shape[1]}")
    
    # Create validation split
    val_size = int(0.1 * len(X_train))
    X_val, y_val = X_train[:val_size], y_train[:val_size]
    X_train, y_train = X_train[val_size:], y_train[val_size:]
    
    # Build model
    print(f"\nBuilding {model_type} model...")
    if model_type == 'advanced':
        model = build_advanced_model()
    else:
        model = build_simple_model()
    
    model.summary()
    
    # Compile
    optimizer = Adam(learning_rate=learning_rate)
    loss = CategoricalCrossEntropy()
    model.compile(optimizer=optimizer, loss=loss)
    
    # Train
    print(f"\nTraining for {epochs} epochs (batch_size={batch_size})...")
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_val, y_val),
        verbose=True
    )
    
    # Evaluate
    print("\n" + "=" * 60)
    print("Final Evaluation")
    print("=" * 60)
    
    train_loss, train_acc = model.evaluate(X_train, y_train)
    test_loss, test_acc = model.evaluate(X_test, y_test)
    
    print(f"\nTraining - Loss: {train_loss:.4f}, Accuracy: {train_acc:.2%}")
    print(f"Test - Loss: {test_loss:.4f}, Accuracy: {test_acc:.2%}")
    
    # Show some predictions
    print("\nSample Predictions:")
    predictions = model.predict(X_test[:10])
    pred_classes = np.argmax(predictions, axis=1)
    true_classes = np.argmax(y_test[:10], axis=1)
    
    for i in range(10):
        correct = "✓" if pred_classes[i] == true_classes[i] else "✗"
        conf = predictions[i, pred_classes[i]]
        print(f"  Sample {i+1}: Predicted={pred_classes[i]}, True={true_classes[i]}, Conf={conf:.2%} {correct}")
    
    return model, history


def visualize_mnist_results(model, history, save_plots: bool = False):
    """Visualize training results."""
    try:
        from visualizations import plot_training_history, plot_weights
        
        # Training curves
        save_path = "mnist_training.png" if save_plots else None
        plot_training_history(history, save_path=save_path)
        
        # Weight visualization
        save_path = "mnist_weights" if save_plots else None
        plot_weights(model, layer_indices=[0], save_path=save_path)
        
    except ImportError:
        print("Visualization requires matplotlib.")


if __name__ == "__main__":
    # Train simple model
    print("\n" + "=" * 60)
    print("Training Simple Model")
    print("=" * 60)
    model_simple, history_simple = train_mnist(
        model_type='simple',
        epochs=15,
        batch_size=32,
        learning_rate=0.001
    )
    
    # Train advanced model (with BatchNorm and Dropout)
    print("\n" + "=" * 60)
    print("Training Advanced Model")
    print("=" * 60)
    model_advanced, history_advanced = train_mnist(
        model_type='advanced',
        epochs=15,
        batch_size=32,
        learning_rate=0.001
    )
    
    # Save models
    model_simple.save("mnist_simple.npz")
    model_advanced.save("mnist_advanced.npz")
    
    # Visualize
    try:
        visualize_mnist_results(model_advanced, history_advanced, save_plots=False)
    except Exception as e:
        print(f"\nVisualization skipped: {e}")
    
    print("\n✓ MNIST example completed successfully!")

