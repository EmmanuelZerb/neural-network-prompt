"""
XOR Problem - Classic neural network benchmark.

The XOR (exclusive or) problem is a classic example that cannot be solved
by a single-layer perceptron, demonstrating the need for hidden layers.

XOR Truth Table:
    Input A | Input B | Output
    --------|---------|-------
       0    |    0    |   0
       0    |    1    |   1
       1    |    0    |   1
       1    |    1    |   0
"""

import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nn import Sequential, Dense, ReLU, Sigmoid, Tanh
from nn import Adam, SGD, BinaryCrossEntropy


def create_xor_data():
    """Create XOR dataset."""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
    y = np.array([[0], [1], [1], [0]], dtype=np.float64)
    return X, y


def train_xor_model(hidden_size: int = 4, epochs: int = 1000, learning_rate: float = 0.1):
    """
    Train a neural network to solve the XOR problem.
    
    Parameters
    ----------
    hidden_size : int
        Number of neurons in hidden layer.
    epochs : int
        Number of training epochs.
    learning_rate : float
        Learning rate for optimizer.
    
    Returns
    -------
    tuple
        (model, history)
    """
    print("=" * 50)
    print("XOR Problem - Neural Network from Scratch")
    print("=" * 50)
    
    # Create data
    X, y = create_xor_data()
    print(f"\nDataset:")
    print(f"  Inputs: {X.tolist()}")
    print(f"  Targets: {y.flatten().tolist()}")
    
    # Build model
    model = Sequential()
    model.add(Dense(2, hidden_size, initializer='xavier'))
    model.add(Tanh())
    model.add(Dense(hidden_size, 1, initializer='xavier'))
    model.add(Sigmoid())
    
    print(f"\nModel Architecture:")
    model.summary()
    
    # Compile
    optimizer = Adam(learning_rate=learning_rate)
    loss = BinaryCrossEntropy()
    model.compile(optimizer=optimizer, loss=loss)
    
    # Train
    print(f"\nTraining with Adam optimizer (lr={learning_rate})...")
    history = model.fit(X, y, epochs=epochs, batch_size=4, verbose=True)
    
    # Evaluate
    print("\n" + "=" * 50)
    print("Results")
    print("=" * 50)
    
    predictions = model.predict(X)
    print(f"\nPredictions:")
    for i in range(len(X)):
        pred = predictions[i, 0]
        pred_class = 1 if pred > 0.5 else 0
        correct = "✓" if pred_class == y[i, 0] else "✗"
        print(f"  {X[i].tolist()} -> {pred:.4f} (class {pred_class}) {correct}")
    
    final_loss, accuracy = model.evaluate(X, y)
    print(f"\nFinal Loss: {final_loss:.6f}")
    print(f"Accuracy: {accuracy:.2%}")
    
    return model, history


def compare_optimizers():
    """Compare different optimizers on the XOR problem."""
    print("\n" + "=" * 50)
    print("Optimizer Comparison on XOR Problem")
    print("=" * 50)
    
    X, y = create_xor_data()
    epochs = 500
    
    optimizers = {
        'SGD': SGD(learning_rate=0.5),
        'SGD + Momentum': SGD(learning_rate=0.5, momentum=0.9),
        'Adam': Adam(learning_rate=0.1)
    }
    
    results = {}
    
    for name, optimizer in optimizers.items():
        print(f"\nTraining with {name}...")
        
        # Build model
        np.random.seed(42)  # Same initialization
        model = Sequential()
        model.add(Dense(2, 4, initializer='xavier'))
        model.add(Tanh())
        model.add(Dense(4, 1, initializer='xavier'))
        model.add(Sigmoid())
        
        model.compile(optimizer=optimizer, loss=BinaryCrossEntropy())
        history = model.fit(X, y, epochs=epochs, verbose=False)
        
        final_loss, accuracy = model.evaluate(X, y)
        results[name] = {
            'history': history,
            'final_loss': final_loss,
            'accuracy': accuracy
        }
        
        print(f"  Final Loss: {final_loss:.6f}, Accuracy: {accuracy:.2%}")
    
    return results


def visualize_xor(model, save_plots: bool = False):
    """Visualize the XOR decision boundary."""
    try:
        from visualizations import plot_decision_boundary, plot_training_history
    except ImportError:
        print("Visualizations require matplotlib. Install with: pip install matplotlib")
        return
    
    X, y = create_xor_data()
    
    # Plot decision boundary
    save_path = "xor_decision_boundary.png" if save_plots else None
    plot_decision_boundary(model, X, y, title="XOR Decision Boundary", save_path=save_path)


if __name__ == "__main__":
    # Train basic model
    model, history = train_xor_model(hidden_size=4, epochs=1000, learning_rate=0.1)
    
    # Compare optimizers
    results = compare_optimizers()
    
    # Visualize (if matplotlib available)
    try:
        visualize_xor(model, save_plots=False)
    except Exception as e:
        print(f"\nVisualization skipped: {e}")
    
    print("\n✓ XOR example completed successfully!")

