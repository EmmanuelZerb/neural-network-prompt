"""
Tests for activation functions.
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nn.activations import ReLU, Sigmoid, Tanh, Softmax, LeakyReLU


class TestReLU:
    """Tests for ReLU activation."""
    
    def test_forward(self):
        """Test ReLU forward pass."""
        relu = ReLU()
        X = np.array([[-1, 0, 1], [2, -2, 0.5]])
        output = relu.forward(X)
        
        expected = np.array([[0, 0, 1], [2, 0, 0.5]])
        assert np.allclose(output, expected), f"Expected {expected}, got {output}"
        print("✓ ReLU forward test passed")
    
    def test_backward(self):
        """Test ReLU backward pass."""
        relu = ReLU()
        X = np.array([[-1, 0, 1], [2, -2, 0.5]])
        relu.forward(X)
        
        output_grad = np.ones_like(X)
        input_grad = relu.backward(output_grad)
        
        expected = np.array([[0, 0, 1], [1, 0, 1]])
        assert np.allclose(input_grad, expected), f"Expected {expected}, got {input_grad}"
        print("✓ ReLU backward test passed")


class TestSigmoid:
    """Tests for Sigmoid activation."""
    
    def test_forward(self):
        """Test Sigmoid forward pass."""
        sigmoid = Sigmoid()
        X = np.array([[0, 100, -100]])
        output = sigmoid.forward(X)
        
        assert np.abs(output[0, 0] - 0.5) < 1e-5
        assert output[0, 1] > 0.99
        assert output[0, 2] < 0.01
        print("✓ Sigmoid forward test passed")
    
    def test_backward(self):
        """Test Sigmoid backward pass."""
        sigmoid = Sigmoid()
        X = np.array([[0.0]])
        sigmoid.forward(X)
        
        output_grad = np.array([[1.0]])
        input_grad = sigmoid.backward(output_grad)
        
        # At x=0, sigmoid(0)=0.5, derivative = 0.5 * 0.5 = 0.25
        assert np.abs(input_grad[0, 0] - 0.25) < 1e-5
        print("✓ Sigmoid backward test passed")
    
    def test_numerical_stability(self):
        """Test Sigmoid numerical stability for extreme values."""
        sigmoid = Sigmoid()
        X = np.array([[-1000, 1000]])
        output = sigmoid.forward(X)
        
        assert not np.isnan(output).any(), "NaN in output"
        assert not np.isinf(output).any(), "Inf in output"
        assert output[0, 0] < 1e-10
        assert output[0, 1] > 1 - 1e-10
        print("✓ Sigmoid numerical stability test passed")


class TestTanh:
    """Tests for Tanh activation."""
    
    def test_forward(self):
        """Test Tanh forward pass."""
        tanh = Tanh()
        X = np.array([[0, 1, -1]])
        output = tanh.forward(X)
        
        expected = np.tanh(X)
        assert np.allclose(output, expected)
        print("✓ Tanh forward test passed")
    
    def test_range(self):
        """Test Tanh output range."""
        tanh = Tanh()
        X = np.random.randn(100, 50) * 10
        output = tanh.forward(X)
        
        assert np.all(output >= -1) and np.all(output <= 1)
        print("✓ Tanh range test passed")
    
    def test_backward(self):
        """Test Tanh backward pass."""
        tanh = Tanh()
        X = np.array([[0.0]])
        tanh.forward(X)
        
        output_grad = np.array([[1.0]])
        input_grad = tanh.backward(output_grad)
        
        # At x=0, tanh(0)=0, derivative = 1 - 0² = 1
        assert np.abs(input_grad[0, 0] - 1.0) < 1e-5
        print("✓ Tanh backward test passed")


class TestSoftmax:
    """Tests for Softmax activation."""
    
    def test_forward(self):
        """Test Softmax forward pass."""
        softmax = Softmax()
        X = np.array([[1, 2, 3]])
        output = softmax.forward(X)
        
        # Sum should be 1
        assert np.abs(output.sum() - 1.0) < 1e-5
        # Should be monotonically increasing
        assert output[0, 0] < output[0, 1] < output[0, 2]
        print("✓ Softmax forward test passed")
    
    def test_batch_forward(self):
        """Test Softmax with batch input."""
        softmax = Softmax()
        X = np.random.randn(32, 10)
        output = softmax.forward(X)
        
        # Each row should sum to 1
        row_sums = output.sum(axis=1)
        assert np.allclose(row_sums, 1.0)
        print("✓ Softmax batch forward test passed")
    
    def test_numerical_stability(self):
        """Test Softmax numerical stability."""
        softmax = Softmax()
        X = np.array([[1000, 1001, 1002]])
        output = softmax.forward(X)
        
        assert not np.isnan(output).any(), "NaN in output"
        assert not np.isinf(output).any(), "Inf in output"
        assert np.abs(output.sum() - 1.0) < 1e-5
        print("✓ Softmax numerical stability test passed")
    
    def test_backward(self):
        """Test Softmax backward pass."""
        softmax = Softmax()
        X = np.array([[1.0, 2.0, 3.0]])
        softmax.forward(X)
        
        output_grad = np.array([[1.0, 0.0, 0.0]])
        input_grad = softmax.backward(output_grad)
        
        assert input_grad.shape == X.shape
        print("✓ Softmax backward test passed")


class TestLeakyReLU:
    """Tests for Leaky ReLU activation."""
    
    def test_forward(self):
        """Test Leaky ReLU forward pass."""
        leaky_relu = LeakyReLU(alpha=0.1)
        X = np.array([[-1, 0, 1], [2, -2, 0.5]])
        output = leaky_relu.forward(X)
        
        expected = np.array([[-0.1, 0, 1], [2, -0.2, 0.5]])
        assert np.allclose(output, expected)
        print("✓ Leaky ReLU forward test passed")
    
    def test_backward(self):
        """Test Leaky ReLU backward pass."""
        leaky_relu = LeakyReLU(alpha=0.1)
        X = np.array([[-1, 0, 1], [2, -2, 0.5]])
        leaky_relu.forward(X)
        
        output_grad = np.ones_like(X)
        input_grad = leaky_relu.backward(output_grad)
        
        expected = np.array([[0.1, 0.1, 1], [1, 0.1, 1]])
        assert np.allclose(input_grad, expected)
        print("✓ Leaky ReLU backward test passed")


def run_all_tests():
    """Run all activation tests."""
    print("=" * 50)
    print("Running Activation Tests")
    print("=" * 50)
    
    # ReLU tests
    print("\nReLU Tests:")
    relu_tests = TestReLU()
    relu_tests.test_forward()
    relu_tests.test_backward()
    
    # Sigmoid tests
    print("\nSigmoid Tests:")
    sigmoid_tests = TestSigmoid()
    sigmoid_tests.test_forward()
    sigmoid_tests.test_backward()
    sigmoid_tests.test_numerical_stability()
    
    # Tanh tests
    print("\nTanh Tests:")
    tanh_tests = TestTanh()
    tanh_tests.test_forward()
    tanh_tests.test_range()
    tanh_tests.test_backward()
    
    # Softmax tests
    print("\nSoftmax Tests:")
    softmax_tests = TestSoftmax()
    softmax_tests.test_forward()
    softmax_tests.test_batch_forward()
    softmax_tests.test_numerical_stability()
    softmax_tests.test_backward()
    
    # Leaky ReLU tests
    print("\nLeaky ReLU Tests:")
    leaky_tests = TestLeakyReLU()
    leaky_tests.test_forward()
    leaky_tests.test_backward()
    
    print("\n" + "=" * 50)
    print("All activation tests passed! ✓")
    print("=" * 50)


if __name__ == "__main__":
    run_all_tests()

