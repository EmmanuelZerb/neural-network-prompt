"""
Gradient checking tests.

These tests verify that the analytical gradients computed during
backpropagation match numerical gradients computed using finite differences.
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nn import Sequential, Dense, ReLU, Sigmoid, Tanh, Softmax
from nn import SGD, Adam, MSE, BinaryCrossEntropy, CategoricalCrossEntropy
from nn.utils import gradient_check


def numerical_gradient(model, X, y, epsilon=1e-7):
    """
    Compute numerical gradient using finite differences.
    
    Returns dict of layer_idx -> param_name -> numerical_grad
    """
    numerical_grads = {}
    
    for layer_idx, layer in enumerate(model.layers):
        params = layer.get_params()
        if not params:
            continue
        
        numerical_grads[layer_idx] = {}
        
        for param_name, param in params.items():
            grad = np.zeros_like(param)
            
            it = np.nditer(param, flags=['multi_index'])
            while not it.finished:
                idx = it.multi_index
                original = param[idx]
                
                # f(x + epsilon)
                param[idx] = original + epsilon
                y_pred = model.forward(X, training=False)
                loss_plus = model.loss.forward(y_pred, y)
                
                # f(x - epsilon)
                param[idx] = original - epsilon
                y_pred = model.forward(X, training=False)
                loss_minus = model.loss.forward(y_pred, y)
                
                # Numerical gradient
                grad[idx] = (loss_plus - loss_minus) / (2 * epsilon)
                
                # Restore
                param[idx] = original
                it.iternext()
            
            numerical_grads[layer_idx][param_name] = grad
    
    return numerical_grads


def test_dense_gradient():
    """Test gradient for a simple Dense layer."""
    print("Testing Dense layer gradient...")
    
    np.random.seed(42)
    
    model = Sequential()
    model.add(Dense(3, 2, initializer='random'))
    model.compile(SGD(learning_rate=0.01), MSE())
    
    X = np.random.randn(4, 3)
    y = np.random.randn(4, 2)
    
    # Forward and backward
    y_pred = model.forward(X, training=True)
    loss_grad = model.loss.backward(y_pred, y)
    model.backward(loss_grad)
    
    # Get analytical gradients
    analytical_grads = model.layers[0].get_gradients()
    
    # Compute numerical gradients
    numerical_grads = numerical_gradient(model, X, y)
    
    # Compare
    for param_name in analytical_grads:
        analytical = analytical_grads[param_name]
        numerical = numerical_grads[0][param_name]
        
        diff = np.abs(analytical - numerical)
        max_diff = np.max(diff)
        rel_error = np.max(diff / (np.abs(analytical) + np.abs(numerical) + 1e-8))
        
        assert rel_error < 1e-5, f"Dense {param_name} gradient check failed: rel_error={rel_error:.2e}"
        print(f"  ✓ Dense {param_name}: max_diff={max_diff:.2e}, rel_error={rel_error:.2e}")
    
    print("✓ Dense layer gradient test passed")


def test_relu_gradient():
    """Test gradient through ReLU."""
    print("\nTesting ReLU gradient...")
    
    np.random.seed(42)
    
    model = Sequential()
    model.add(Dense(3, 4, initializer='random'))
    model.add(ReLU())
    model.add(Dense(4, 2, initializer='random'))
    model.compile(SGD(learning_rate=0.01), MSE())
    
    X = np.random.randn(4, 3)
    y = np.random.randn(4, 2)
    
    passed = gradient_check(model, X, y, epsilon=1e-7, tolerance=1e-4, verbose=False)
    assert passed, "ReLU gradient check failed"
    print("✓ ReLU gradient test passed")


def test_sigmoid_gradient():
    """Test gradient through Sigmoid."""
    print("\nTesting Sigmoid gradient...")
    
    np.random.seed(42)
    
    model = Sequential()
    model.add(Dense(3, 4, initializer='random'))
    model.add(Sigmoid())
    model.add(Dense(4, 1, initializer='random'))
    model.add(Sigmoid())
    model.compile(SGD(learning_rate=0.01), BinaryCrossEntropy())
    
    X = np.random.randn(4, 3)
    y = np.random.randint(0, 2, (4, 1)).astype(float)
    
    passed = gradient_check(model, X, y, epsilon=1e-7, tolerance=1e-4, verbose=False)
    assert passed, "Sigmoid gradient check failed"
    print("✓ Sigmoid gradient test passed")


def test_tanh_gradient():
    """Test gradient through Tanh."""
    print("\nTesting Tanh gradient...")
    
    np.random.seed(42)
    
    model = Sequential()
    model.add(Dense(3, 4, initializer='random'))
    model.add(Tanh())
    model.add(Dense(4, 2, initializer='random'))
    model.compile(SGD(learning_rate=0.01), MSE())
    
    X = np.random.randn(4, 3)
    y = np.random.randn(4, 2)
    
    passed = gradient_check(model, X, y, epsilon=1e-7, tolerance=1e-4, verbose=False)
    assert passed, "Tanh gradient check failed"
    print("✓ Tanh gradient test passed")


def test_softmax_cce_gradient():
    """Test gradient through Softmax + Categorical Cross-Entropy."""
    print("\nTesting Softmax + CCE gradient...")
    
    np.random.seed(42)
    
    model = Sequential()
    model.add(Dense(3, 4, initializer='random'))
    model.add(ReLU())
    model.add(Dense(4, 3, initializer='random'))
    model.add(Softmax())
    model.compile(SGD(learning_rate=0.01), CategoricalCrossEntropy())
    
    X = np.random.randn(4, 3)
    y = np.eye(3)[np.random.randint(0, 3, 4)]  # One-hot encoded
    
    passed = gradient_check(model, X, y, epsilon=1e-7, tolerance=1e-4, verbose=False)
    assert passed, "Softmax + CCE gradient check failed"
    print("✓ Softmax + CCE gradient test passed")


def test_deep_network_gradient():
    """Test gradient through a deeper network."""
    print("\nTesting deep network gradient...")
    
    np.random.seed(42)
    
    model = Sequential()
    model.add(Dense(4, 8, initializer='random'))
    model.add(ReLU())
    model.add(Dense(8, 4, initializer='random'))
    model.add(ReLU())
    model.add(Dense(4, 2, initializer='random'))
    model.compile(SGD(learning_rate=0.01), MSE())
    
    X = np.random.randn(8, 4)
    y = np.random.randn(8, 2)
    
    passed = gradient_check(model, X, y, epsilon=1e-7, tolerance=1e-4, verbose=False)
    assert passed, "Deep network gradient check failed"
    print("✓ Deep network gradient test passed")


def run_all_tests():
    """Run all gradient tests."""
    print("=" * 50)
    print("Running Gradient Checking Tests")
    print("=" * 50)
    
    test_dense_gradient()
    test_relu_gradient()
    test_sigmoid_gradient()
    test_tanh_gradient()
    test_softmax_cce_gradient()
    test_deep_network_gradient()
    
    print("\n" + "=" * 50)
    print("All gradient tests passed! ✓")
    print("=" * 50)


if __name__ == "__main__":
    run_all_tests()

