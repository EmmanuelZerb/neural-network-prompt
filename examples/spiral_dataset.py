"""
Spiral Dataset - Non-linear classification challenge.

The spiral dataset is a classic benchmark for demonstrating
the ability of neural networks to learn complex, non-linear
decision boundaries.
"""

import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nn import Sequential, Dense, ReLU, Tanh, Softmax, LeakyReLU
from nn.layers import Dropout, BatchNorm
from nn import Adam, SGD, CategoricalCrossEntropy
from nn.utils import one_hot_encode, train_test_split


def generate_spiral_data(n_samples: int = 400, n_classes: int = 3, noise: float = 0.2):
    """
    Generate spiral dataset.
    
    Parameters
    ----------
    n_samples : int
        Total number of samples.
    n_classes : int
        Number of spiral arms (classes).
    noise : float
        Amount of noise to add.
    
    Returns
    -------
    tuple
        (X, y) where X is (n_samples, 2) and y is one-hot encoded.
    """
    np.random.seed(42)
    
    samples_per_class = n_samples // n_classes
    X = np.zeros((n_samples, 2))
    y = np.zeros(n_samples, dtype=int)
    
    for class_idx in range(n_classes):
        start_idx = class_idx * samples_per_class
        end_idx = start_idx + samples_per_class
        
        # Generate spiral
        r = np.linspace(0.1, 1, samples_per_class)
        theta = np.linspace(
            class_idx * 4 * np.pi / n_classes,
            (class_idx + 2) * 4 * np.pi / n_classes,
            samples_per_class
        ) + np.random.randn(samples_per_class) * noise
        
        X[start_idx:end_idx, 0] = r * np.sin(theta)
        X[start_idx:end_idx, 1] = r * np.cos(theta)
        y[start_idx:end_idx] = class_idx
    
    # Add noise
    X += np.random.randn(n_samples, 2) * noise * 0.1
    
    # Shuffle
    indices = np.random.permutation(n_samples)
    X = X[indices]
    y = y[indices]
    
    return X, one_hot_encode(y, n_classes)


def generate_moons_data(n_samples: int = 400, noise: float = 0.1):
    """Generate two interleaving half circles."""
    np.random.seed(42)
    
    n_samples_per_class = n_samples // 2
    
    # First moon
    theta1 = np.linspace(0, np.pi, n_samples_per_class)
    X1 = np.column_stack([np.cos(theta1), np.sin(theta1)])
    X1 += np.random.randn(n_samples_per_class, 2) * noise
    
    # Second moon
    theta2 = np.linspace(0, np.pi, n_samples_per_class)
    X2 = np.column_stack([1 - np.cos(theta2), 1 - np.sin(theta2) - 0.5])
    X2 += np.random.randn(n_samples_per_class, 2) * noise
    
    X = np.vstack([X1, X2])
    y = np.array([0] * n_samples_per_class + [1] * n_samples_per_class)
    
    # Shuffle
    indices = np.random.permutation(n_samples)
    
    return X[indices], one_hot_encode(y[indices], 2)


def build_spiral_model(n_classes: int = 3, architecture: str = 'deep'):
    """
    Build a model for spiral classification.
    
    Parameters
    ----------
    n_classes : int
        Number of classes.
    architecture : str
        'shallow' or 'deep'
    """
    model = Sequential()
    
    if architecture == 'shallow':
        model.add(Dense(2, 64, initializer='he'))
        model.add(ReLU())
        model.add(Dense(64, n_classes, initializer='xavier'))
    else:
        model.add(Dense(2, 64, initializer='he'))
        model.add(ReLU())
        model.add(Dense(64, 64, initializer='he'))
        model.add(ReLU())
        model.add(Dense(64, 32, initializer='he'))
        model.add(ReLU())
        model.add(Dense(32, n_classes, initializer='xavier'))
    
    model.add(Softmax())
    return model


def train_spiral(
    dataset: str = 'spiral',
    architecture: str = 'deep',
    epochs: int = 500,
    learning_rate: float = 0.01
):
    """
    Train on spiral or moons dataset.
    
    Parameters
    ----------
    dataset : str
        'spiral' or 'moons'
    architecture : str
        'shallow' or 'deep'
    epochs : int
        Number of epochs.
    learning_rate : float
        Learning rate.
    
    Returns
    -------
    tuple
        (model, history, X, y)
    """
    print("=" * 60)
    print(f"Non-linear Classification - {dataset.capitalize()} Dataset")
    print("=" * 60)
    
    # Generate data
    if dataset == 'spiral':
        X, y = generate_spiral_data(n_samples=600, n_classes=3, noise=0.15)
        n_classes = 3
    else:
        X, y = generate_moons_data(n_samples=600, noise=0.1)
        n_classes = 2
    
    print(f"\nDataset: {len(X)} samples, {n_classes} classes")
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Build model
    model = build_spiral_model(n_classes=n_classes, architecture=architecture)
    print(f"\nModel Architecture ({architecture}):")
    model.summary()
    
    # Compile
    optimizer = Adam(learning_rate=learning_rate)
    loss = CategoricalCrossEntropy()
    model.compile(optimizer=optimizer, loss=loss)
    
    # Train
    print(f"\nTraining for {epochs} epochs...")
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=32,
        validation_data=(X_test, y_test),
        verbose=True
    )
    
    # Evaluate
    test_loss, test_acc = model.evaluate(X_test, y_test)
    
    print("\n" + "=" * 60)
    print("Results")
    print("=" * 60)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.2%}")
    
    return model, history, X, y


def visualize_spiral(model, X, y, history, dataset_name, save_plots=False):
    """Visualize spiral classification results."""
    try:
        import matplotlib.pyplot as plt
        from visualizations import plot_decision_boundary, plot_training_history
    except ImportError:
        print("Visualization requires matplotlib.")
        return
    
    # Decision boundary
    save_path = f"{dataset_name}_boundary.png" if save_plots else None
    plot_decision_boundary(
        model, X, y,
        resolution=150,
        title=f'{dataset_name.capitalize()} Classification - Decision Boundary',
        save_path=save_path
    )
    
    # Training history
    save_path = f"{dataset_name}_history.png" if save_plots else None
    plot_training_history(history, save_path=save_path)


def compare_architectures():
    """Compare shallow vs deep architectures on spiral data."""
    print("\n" + "=" * 60)
    print("Architecture Comparison")
    print("=" * 60)
    
    X, y = generate_spiral_data(n_samples=600, n_classes=3, noise=0.15)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    results = {}
    
    for arch in ['shallow', 'deep']:
        print(f"\nTraining {arch} network...")
        
        np.random.seed(42)
        model = build_spiral_model(n_classes=3, architecture=arch)
        model.compile(Adam(learning_rate=0.01), CategoricalCrossEntropy())
        
        history = model.fit(X_train, y_train, epochs=300, batch_size=32, 
                           validation_data=(X_test, y_test), verbose=False)
        
        test_loss, test_acc = model.evaluate(X_test, y_test)
        results[arch] = {
            'model': model,
            'history': history,
            'accuracy': test_acc,
            'loss': test_loss
        }
        
        print(f"  {arch.capitalize()} - Loss: {test_loss:.4f}, Accuracy: {test_acc:.2%}")
    
    return results, X, y


if __name__ == "__main__":
    # Train on spiral dataset
    print("\n" + "=" * 60)
    print("SPIRAL DATASET")
    print("=" * 60)
    model_spiral, history_spiral, X_spiral, y_spiral = train_spiral(
        dataset='spiral',
        architecture='deep',
        epochs=500,
        learning_rate=0.01
    )
    
    # Train on moons dataset
    print("\n" + "=" * 60)
    print("MOONS DATASET")
    print("=" * 60)
    model_moons, history_moons, X_moons, y_moons = train_spiral(
        dataset='moons',
        architecture='deep',
        epochs=300,
        learning_rate=0.01
    )
    
    # Compare architectures
    results, X, y = compare_architectures()
    
    # Visualize
    try:
        visualize_spiral(model_spiral, X_spiral, y_spiral, history_spiral, 'spiral', save_plots=False)
        visualize_spiral(model_moons, X_moons, y_moons, history_moons, 'moons', save_plots=False)
    except Exception as e:
        print(f"\nVisualization skipped: {e}")
    
    print("\n✓ Spiral dataset example completed successfully!")

