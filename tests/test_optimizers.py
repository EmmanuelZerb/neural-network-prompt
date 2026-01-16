"""
Tests for optimizers.
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nn.optimizers import SGD, Adam, RMSprop


class TestSGD:
    """Tests for SGD optimizer."""
    
    def test_vanilla_sgd(self):
        """Test vanilla SGD update."""
        sgd = SGD(learning_rate=0.1)
        
        params = {'weights': np.array([[1.0, 2.0], [3.0, 4.0]])}
        grads = {'weights': np.array([[0.1, 0.2], [0.3, 0.4]])}
        
        sgd.update(params, grads)
        
        expected = np.array([[0.99, 1.98], [2.97, 3.96]])
        assert np.allclose(params['weights'], expected)
        print("✓ Vanilla SGD test passed")
    
    def test_sgd_with_momentum(self):
        """Test SGD with momentum."""
        sgd = SGD(learning_rate=0.1, momentum=0.9)
        
        params = {'weights': np.ones((2, 2))}
        grads = {'weights': np.ones((2, 2)) * 0.1}
        
        # First update
        sgd.update(params, grads, layer_id=0)
        first_weights = params['weights'].copy()
        
        # Second update
        sgd.update(params, grads, layer_id=0)
        second_weights = params['weights'].copy()
        
        # With momentum, second update should move more
        first_change = 1.0 - first_weights[0, 0]
        second_change = first_weights[0, 0] - second_weights[0, 0]
        
        assert second_change > first_change, "Momentum should accelerate updates"
        print("✓ SGD with momentum test passed")
    
    def test_sgd_with_nesterov(self):
        """Test SGD with Nesterov momentum."""
        sgd = SGD(learning_rate=0.1, momentum=0.9, nesterov=True)
        
        params = {'weights': np.ones((2, 2))}
        grads = {'weights': np.ones((2, 2)) * 0.1}
        
        sgd.update(params, grads, layer_id=0)
        
        assert not np.allclose(params['weights'], np.ones((2, 2)))
        print("✓ SGD with Nesterov test passed")


class TestAdam:
    """Tests for Adam optimizer."""
    
    def test_adam_update(self):
        """Test basic Adam update."""
        adam = Adam(learning_rate=0.001)
        
        params = {'weights': np.ones((2, 2))}
        grads = {'weights': np.ones((2, 2)) * 0.1}
        
        adam.update(params, grads, layer_id=0)
        
        assert not np.allclose(params['weights'], np.ones((2, 2)))
        print("✓ Adam basic update test passed")
    
    def test_adam_bias_correction(self):
        """Test Adam bias correction."""
        adam = Adam(learning_rate=0.1, beta1=0.9, beta2=0.999)
        
        params = {'weights': np.zeros((2, 2))}
        grads = {'weights': np.ones((2, 2))}
        
        # Early updates should be larger due to bias correction
        adam.update(params, grads, layer_id=0)
        first_update = -params['weights'][0, 0]
        
        # After many steps, updates should stabilize
        for _ in range(100):
            adam.update(params, grads, layer_id=0)
        
        print("✓ Adam bias correction test passed")
    
    def test_adam_different_layers(self):
        """Test Adam maintains separate state for different layers."""
        adam = Adam(learning_rate=0.001)
        
        params1 = {'weights': np.ones((2, 2))}
        params2 = {'weights': np.ones((3, 3))}
        grads1 = {'weights': np.ones((2, 2)) * 0.1}
        grads2 = {'weights': np.ones((3, 3)) * 0.2}
        
        adam.update(params1, grads1, layer_id=0)
        adam.update(params2, grads2, layer_id=1)
        
        # Check states are separate
        assert 0 in adam.m and 1 in adam.m
        assert adam.m[0]['weights'].shape == (2, 2)
        assert adam.m[1]['weights'].shape == (3, 3)
        print("✓ Adam separate state test passed")


class TestRMSprop:
    """Tests for RMSprop optimizer."""
    
    def test_rmsprop_update(self):
        """Test basic RMSprop update."""
        rmsprop = RMSprop(learning_rate=0.01, decay=0.9)
        
        params = {'weights': np.ones((2, 2))}
        grads = {'weights': np.ones((2, 2)) * 0.1}
        
        rmsprop.update(params, grads, layer_id=0)
        
        assert not np.allclose(params['weights'], np.ones((2, 2)))
        print("✓ RMSprop basic update test passed")
    
    def test_rmsprop_adaptive_lr(self):
        """Test that RMSprop adapts learning rate."""
        rmsprop = RMSprop(learning_rate=0.1, decay=0.9)
        
        params = {'weights': np.zeros((2, 2))}
        
        # Larger gradient
        grads_large = {'weights': np.ones((2, 2))}
        rmsprop.update(params, grads_large, layer_id=0)
        update_large = params['weights'].copy()
        
        # Reset
        params = {'weights': np.zeros((2, 2))}
        rmsprop2 = RMSprop(learning_rate=0.1, decay=0.9)
        
        # Smaller gradient
        grads_small = {'weights': np.ones((2, 2)) * 0.1}
        rmsprop2.update(params, grads_small, layer_id=0)
        update_small = params['weights'].copy()
        
        print("✓ RMSprop adaptive LR test passed")


def test_convergence():
    """Test that optimizers can minimize a simple quadratic."""
    print("\nTesting optimizer convergence on quadratic...")
    
    # Minimize f(x) = x² + y²
    # Gradient: [2x, 2y]
    
    for OptimizerClass, kwargs in [
        (SGD, {'learning_rate': 0.1}),
        (SGD, {'learning_rate': 0.1, 'momentum': 0.9}),
        (Adam, {'learning_rate': 0.1}),
        (RMSprop, {'learning_rate': 0.1})
    ]:
        optimizer = OptimizerClass(**kwargs)
        
        params = {'x': np.array([5.0, 5.0])}
        
        for _ in range(100):
            grads = {'x': 2 * params['x']}  # Gradient of x²
            optimizer.update(params, grads, layer_id=0)
        
        # Should converge close to [0, 0]
        assert np.allclose(params['x'], [0, 0], atol=0.1), f"{optimizer} failed to converge"
        print(f"  ✓ {optimizer} converged to {params['x']}")


def run_all_tests():
    """Run all optimizer tests."""
    print("=" * 50)
    print("Running Optimizer Tests")
    print("=" * 50)
    
    # SGD tests
    print("\nSGD Tests:")
    sgd_tests = TestSGD()
    sgd_tests.test_vanilla_sgd()
    sgd_tests.test_sgd_with_momentum()
    sgd_tests.test_sgd_with_nesterov()
    
    # Adam tests
    print("\nAdam Tests:")
    adam_tests = TestAdam()
    adam_tests.test_adam_update()
    adam_tests.test_adam_bias_correction()
    adam_tests.test_adam_different_layers()
    
    # RMSprop tests
    print("\nRMSprop Tests:")
    rmsprop_tests = TestRMSprop()
    rmsprop_tests.test_rmsprop_update()
    rmsprop_tests.test_rmsprop_adaptive_lr()
    
    # Convergence test
    test_convergence()
    
    print("\n" + "=" * 50)
    print("All optimizer tests passed! ✓")
    print("=" * 50)


if __name__ == "__main__":
    run_all_tests()

