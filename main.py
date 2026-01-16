"""
Neural Network from Scratch - Main Demo

This script demonstrates the neural network library by training
models on different problems: XOR, classification, and regression.
"""

import numpy as np
import sys

# Import neural network library
from nn import Sequential, Dense, ReLU, Sigmoid, Tanh, Softmax, LeakyReLU
from nn.layers import Dropout, BatchNorm
from nn import Adam, SGD, RMSprop
from nn import MSE, BinaryCrossEntropy, CategoricalCrossEntropy
from nn.utils import one_hot_encode, normalize, train_test_split, gradient_check


def demo_xor():
    """Demonstrate XOR problem solution."""
    print("\n" + "=" * 60)
    print("[NN] Demo 1: XOR Problem")
    print("=" * 60)
    
    # XOR data
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
    y = np.array([[0], [1], [1], [0]], dtype=np.float64)
    
    print("XOR Truth Table:")
    print("  [0,0] -> 0")
    print("  [0,1] -> 1")
    print("  [1,0] -> 1")
    print("  [1,1] -> 0")
    
    # Build model
    model = Sequential()
    model.add(Dense(2, 8, initializer='xavier'))
    model.add(Tanh())
    model.add(Dense(8, 1, initializer='xavier'))
    model.add(Sigmoid())
    
    model.compile(optimizer=Adam(learning_rate=0.1), loss=BinaryCrossEntropy())
    
    print("\nModel Architecture:")
    model.summary()
    
    # Train
    print("\nTraining...")
    history = model.fit(X, y, epochs=500, verbose=False)
    
    # Results
    predictions = model.predict(X)
    print("\nResults:")
    for i in range(len(X)):
        pred = predictions[i, 0]
        pred_class = 1 if pred > 0.5 else 0
        correct = "[OK]" if pred_class == y[i, 0] else "[X]"
        print(f"  {X[i].tolist()} -> {pred:.4f} (class {pred_class}) {correct}")
    
    _, accuracy = model.evaluate(X, y)
    print(f"\nAccuracy: {accuracy:.2%}")
    return model, history


def demo_classification():
    """Demonstrate multi-class classification."""
    print("\n" + "=" * 60)
    print("[NN] Demo 2: Multi-class Classification (Spiral)")
    print("=" * 60)
    
    # Generate spiral data
    np.random.seed(42)
    n_samples = 300
    n_classes = 3
    samples_per_class = n_samples // n_classes
    
    X = np.zeros((n_samples, 2))
    y = np.zeros(n_samples, dtype=int)
    
    for class_idx in range(n_classes):
        start_idx = class_idx * samples_per_class
        end_idx = start_idx + samples_per_class
        r = np.linspace(0.1, 1, samples_per_class)
        theta = np.linspace(
            class_idx * 4 * np.pi / n_classes,
            (class_idx + 2) * 4 * np.pi / n_classes,
            samples_per_class
        ) + np.random.randn(samples_per_class) * 0.15
        X[start_idx:end_idx, 0] = r * np.sin(theta)
        X[start_idx:end_idx, 1] = r * np.cos(theta)
        y[start_idx:end_idx] = class_idx
    
    # Shuffle
    idx = np.random.permutation(n_samples)
    X, y = X[idx], y[idx]
    y_onehot = one_hot_encode(y, n_classes)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y_onehot, test_size=0.2)
    
    print(f"Dataset: {n_samples} samples, {n_classes} classes")
    print(f"Training: {len(X_train)}, Test: {len(X_test)}")
    
    # Build model
    model = Sequential()
    model.add(Dense(2, 64, initializer='he'))
    model.add(ReLU())
    model.add(Dense(64, 32, initializer='he'))
    model.add(ReLU())
    model.add(Dense(32, n_classes, initializer='xavier'))
    model.add(Softmax())
    
    model.compile(optimizer=Adam(learning_rate=0.01), loss=CategoricalCrossEntropy())
    
    print("\nModel Architecture:")
    model.summary()
    
    # Train
    print("\nTraining...")
    history = model.fit(X_train, y_train, epochs=200, batch_size=32, 
                       validation_data=(X_test, y_test), verbose=True)
    
    # Evaluate
    test_loss, test_acc = model.evaluate(X_test, y_test)
    print(f"\nTest Accuracy: {test_acc:.2%}")
    
    return model, history


def demo_regression():
    """Demonstrate regression."""
    print("\n" + "=" * 60)
    print("[NN] Demo 3: Regression (Sine Wave)")
    print("=" * 60)
    
    # Generate sine data
    np.random.seed(42)
    X = np.linspace(-2 * np.pi, 2 * np.pi, 200).reshape(-1, 1)
    y = np.sin(X) + np.random.randn(200, 1) * 0.1
    
    # Normalize
    X_norm, _, _ = normalize(X)
    y_norm, y_mean, y_std = normalize(y)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X_norm, y_norm, test_size=0.2)
    
    print(f"Dataset: {len(X)} samples")
    print(f"Training: {len(X_train)}, Test: {len(X_test)}")
    
    # Build model
    model = Sequential()
    model.add(Dense(1, 32, initializer='he'))
    model.add(Tanh())
    model.add(Dense(32, 32, initializer='he'))
    model.add(Tanh())
    model.add(Dense(32, 1, initializer='xavier'))
    
    model.compile(optimizer=Adam(learning_rate=0.01), loss=MSE())
    
    print("\nModel Architecture:")
    model.summary()
    
    # Train
    print("\nTraining...")
    history = model.fit(X_train, y_train, epochs=200, batch_size=16,
                       validation_data=(X_test, y_test), verbose=True)
    
    # Evaluate
    y_pred = model.predict(X_test)
    mse = np.mean((y_pred - y_test) ** 2)
    r2 = 1 - np.sum((y_test - y_pred) ** 2) / np.sum((y_test - np.mean(y_test)) ** 2)
    
    print(f"\nTest MSE: {mse:.6f}")
    print(f"Test R²: {r2:.4f}")
    
    return model, history


def demo_gradient_check():
    """Demonstrate gradient checking."""
    print("\n" + "=" * 60)
    print("[NN] Demo 4: Gradient Checking")
    print("=" * 60)
    
    np.random.seed(42)
    
    # Simple model with Tanh (smooth activation, better for gradient checking)
    model = Sequential()
    model.add(Dense(3, 4, initializer='random'))
    model.add(Tanh())  # Tanh is smooth and differentiable everywhere
    model.add(Dense(4, 2, initializer='random'))
    model.compile(SGD(learning_rate=0.01), MSE())
    
    # Sample data
    X = np.random.randn(4, 3)
    y = np.random.randn(4, 2)
    
    print("Checking gradients against numerical approximation...")
    print("(Using Tanh activation - smooth and differentiable everywhere)")
    passed = gradient_check(model, X, y, epsilon=1e-7, tolerance=1e-4, verbose=True)
    
    return passed


def run_tests():
    """Run test suite."""
    print("\n" + "=" * 60)
    print("[TEST] Running Test Suite")
    print("=" * 60)
    
    try:
        from tests.test_layers import run_all_tests as test_layers
        from tests.test_activations import run_all_tests as test_activations
        from tests.test_gradients import run_all_tests as test_gradients
        from tests.test_optimizers import run_all_tests as test_optimizers
        
        test_layers()
        test_activations()
        test_gradients()
        test_optimizers()
        
        print("\n" + "=" * 60)
        print("[OK] All tests passed!")
        print("=" * 60)
        return True
    except Exception as e:
        print(f"\n[FAIL] Test failed: {e}")
        return False


def main():
    """Main entry point."""
    print("=" * 60)
    print("Neural Network from Scratch")
    print("A modular deep learning library built with NumPy")
    print("=" * 60)
    
    # Run demos
    demo_xor()
    demo_classification()
    demo_regression()
    demo_gradient_check()
    
    # Summary
    print("\n" + "=" * 60)
    print("[OK] All demos completed successfully!")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Run tests: python -m pytest tests/ -v")
    print("  2. Try examples: python examples/xor_problem.py")
    print("  3. Explore MNIST: python examples/mnist_classifier.py")
    print("  4. Visualize: check visualizations/ module")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Neural Network from Scratch")
    parser.add_argument('--test', action='store_true', help='Run test suite')
    parser.add_argument('--demo', type=str, choices=['xor', 'classification', 'regression', 'all'],
                       default='all', help='Run specific demo')
    args = parser.parse_args()
    
    if args.test:
        run_tests()
    else:
        if args.demo == 'xor':
            demo_xor()
        elif args.demo == 'classification':
            demo_classification()
        elif args.demo == 'regression':
            demo_regression()
        else:
            main()

