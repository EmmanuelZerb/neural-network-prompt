"""
Tests for neural network layers.
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nn.layers import Dense, Dropout, BatchNorm


class TestDenseLayer:
    """Tests for Dense layer."""
    
    def test_forward_shape(self):
        """Test that forward pass produces correct output shape."""
        layer = Dense(10, 5)
        X = np.random.randn(32, 10)
        output = layer.forward(X)
        
        assert output.shape == (32, 5), f"Expected (32, 5), got {output.shape}"
        print("✓ Dense forward shape test passed")
    
    def test_backward_shape(self):
        """Test that backward pass produces correct gradient shape."""
        layer = Dense(10, 5)
        X = np.random.randn(32, 10)
        
        # Forward
        layer.forward(X)
        
        # Backward
        output_grad = np.random.randn(32, 5)
        input_grad = layer.backward(output_grad)
        
        assert input_grad.shape == (32, 10), f"Expected (32, 10), got {input_grad.shape}"
        assert layer.dW.shape == (10, 5), f"Expected dW shape (10, 5), got {layer.dW.shape}"
        assert layer.db.shape == (1, 5), f"Expected db shape (1, 5), got {layer.db.shape}"
        print("✓ Dense backward shape test passed")
    
    def test_weight_initialization(self):
        """Test different weight initializers."""
        for init in ['xavier', 'he', 'random']:
            layer = Dense(100, 50, initializer=init)
            weights = layer.weights
            
            assert weights.shape == (100, 50)
            assert not np.allclose(weights, 0), f"{init} initialization produced all zeros"
            print(f"✓ Dense {init} initialization test passed")
    
    def test_no_bias(self):
        """Test layer without bias."""
        layer = Dense(10, 5, use_bias=False)
        assert layer.bias is None
        print("✓ Dense no bias test passed")
    
    def test_params(self):
        """Test get/set params."""
        layer = Dense(10, 5)
        params = layer.get_params()
        
        assert 'weights' in params
        assert 'bias' in params
        
        new_weights = np.ones((10, 5))
        layer.set_params({'weights': new_weights})
        
        assert np.allclose(layer.weights, new_weights)
        print("✓ Dense params test passed")


class TestDropout:
    """Tests for Dropout layer."""
    
    def test_training_mode(self):
        """Test dropout in training mode."""
        dropout = Dropout(rate=0.5)
        dropout.training = True
        
        np.random.seed(42)
        X = np.ones((100, 50))
        output = dropout.forward(X)
        
        # Should have some zeros
        zeros_ratio = np.mean(output == 0)
        assert 0.3 < zeros_ratio < 0.7, f"Expected ~50% zeros, got {zeros_ratio:.2%}"
        print("✓ Dropout training mode test passed")
    
    def test_inference_mode(self):
        """Test dropout in inference mode."""
        dropout = Dropout(rate=0.5)
        dropout.training = False
        
        X = np.ones((100, 50))
        output = dropout.forward(X)
        
        # Should pass through unchanged
        assert np.allclose(output, X)
        print("✓ Dropout inference mode test passed")
    
    def test_backward(self):
        """Test dropout backward pass."""
        dropout = Dropout(rate=0.3)
        dropout.training = True
        
        X = np.random.randn(32, 10)
        dropout.forward(X)
        
        output_grad = np.ones((32, 10))
        input_grad = dropout.backward(output_grad)
        
        assert input_grad.shape == X.shape
        print("✓ Dropout backward test passed")


class TestBatchNorm:
    """Tests for BatchNorm layer."""
    
    def test_forward_shape(self):
        """Test BatchNorm forward pass shape."""
        bn = BatchNorm()
        X = np.random.randn(32, 64)
        output = bn.forward(X)
        
        assert output.shape == X.shape
        print("✓ BatchNorm forward shape test passed")
    
    def test_normalization(self):
        """Test that BatchNorm normalizes activations."""
        bn = BatchNorm()
        bn.training = True
        
        X = np.random.randn(32, 64) * 10 + 5  # Non-zero mean, high variance
        output = bn.forward(X)
        
        # After normalization (before scale/shift), mean should be ~0, var ~1
        # With gamma=1, beta=0, output should be close to normalized
        assert np.abs(output.mean()) < 0.5, f"Mean should be ~0, got {output.mean():.4f}"
        assert np.abs(output.std() - 1) < 0.5, f"Std should be ~1, got {output.std():.4f}"
        print("✓ BatchNorm normalization test passed")
    
    def test_backward_shape(self):
        """Test BatchNorm backward pass."""
        bn = BatchNorm()
        bn.training = True
        
        X = np.random.randn(32, 64)
        bn.forward(X)
        
        output_grad = np.random.randn(32, 64)
        input_grad = bn.backward(output_grad)
        
        assert input_grad.shape == X.shape
        assert bn.dgamma is not None
        assert bn.dbeta is not None
        print("✓ BatchNorm backward test passed")


def run_all_tests():
    """Run all layer tests."""
    print("=" * 50)
    print("Running Layer Tests")
    print("=" * 50)
    
    # Dense tests
    print("\nDense Layer Tests:")
    dense_tests = TestDenseLayer()
    dense_tests.test_forward_shape()
    dense_tests.test_backward_shape()
    dense_tests.test_weight_initialization()
    dense_tests.test_no_bias()
    dense_tests.test_params()
    
    # Dropout tests
    print("\nDropout Layer Tests:")
    dropout_tests = TestDropout()
    dropout_tests.test_training_mode()
    dropout_tests.test_inference_mode()
    dropout_tests.test_backward()
    
    # BatchNorm tests
    print("\nBatchNorm Layer Tests:")
    bn_tests = TestBatchNorm()
    bn_tests.test_forward_shape()
    bn_tests.test_normalization()
    bn_tests.test_backward_shape()
    
    print("\n" + "=" * 50)
    print("All layer tests passed! ✓")
    print("=" * 50)


if __name__ == "__main__":
    run_all_tests()

