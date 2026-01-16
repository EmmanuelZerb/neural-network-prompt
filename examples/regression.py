"""
Regression Example - Function approximation with neural networks.

This example demonstrates how to use neural networks for regression
tasks, approximating various mathematical functions.
"""

import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nn import Sequential, Dense, ReLU, Tanh, LeakyReLU
from nn import Adam, SGD, MSE
from nn.utils import train_test_split, normalize


def generate_sin_data(n_samples: int = 500, noise: float = 0.1):
    """Generate sine wave data with noise."""
    np.random.seed(42)
    X = np.linspace(-2 * np.pi, 2 * np.pi, n_samples).reshape(-1, 1)
    y = np.sin(X) + np.random.randn(n_samples, 1) * noise
    return X, y


def generate_polynomial_data(n_samples: int = 500, noise: float = 0.1):
    """Generate polynomial data: y = 0.5x³ - 2x² + x + 1."""
    np.random.seed(42)
    X = np.linspace(-3, 3, n_samples).reshape(-1, 1)
    y = 0.5 * X**3 - 2 * X**2 + X + 1 + np.random.randn(n_samples, 1) * noise
    return X, y


def generate_multivariate_data(n_samples: int = 500, noise: float = 0.1):
    """Generate multivariate data: y = sin(x1) + cos(x2) + x1*x2."""
    np.random.seed(42)
    X = np.random.randn(n_samples, 2) * 2
    y = np.sin(X[:, 0:1]) + np.cos(X[:, 1:2]) + X[:, 0:1] * X[:, 1:2] * 0.3
    y += np.random.randn(n_samples, 1) * noise
    return X, y


def build_regression_model(input_size: int = 1, hidden_sizes: list = [32, 16]):
    """Build a regression model."""
    model = Sequential()
    
    prev_size = input_size
    for hidden_size in hidden_sizes:
        model.add(Dense(prev_size, hidden_size, initializer='he'))
        model.add(Tanh())
        prev_size = hidden_size
    
    model.add(Dense(prev_size, 1, initializer='xavier'))
    
    return model


def train_regression(
    data_type: str = 'sin',
    hidden_sizes: list = [32, 16],
    epochs: int = 200,
    learning_rate: float = 0.01
):
    """
    Train a regression model.
    
    Parameters
    ----------
    data_type : str
        'sin', 'polynomial', or 'multivariate'
    hidden_sizes : list
        List of hidden layer sizes.
    epochs : int
        Number of training epochs.
    learning_rate : float
        Learning rate.
    
    Returns
    -------
    tuple
        (model, history, X_test, y_test, y_pred)
    """
    print("=" * 60)
    print(f"Regression Example - {data_type.capitalize()} Function")
    print("=" * 60)
    
    # Generate data
    if data_type == 'sin':
        X, y = generate_sin_data()
    elif data_type == 'polynomial':
        X, y = generate_polynomial_data()
    else:
        X, y = generate_multivariate_data()
    
    print(f"\nDataset: {len(X)} samples, {X.shape[1]} features")
    
    # Normalize
    X_norm, X_mean, X_std = normalize(X)
    y_norm, y_mean, y_std = normalize(y)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_norm, y_norm, test_size=0.2, random_state=42
    )
    
    print(f"Training: {len(X_train)} samples, Test: {len(X_test)} samples")
    
    # Build model
    model = build_regression_model(input_size=X.shape[1], hidden_sizes=hidden_sizes)
    print(f"\nModel Architecture:")
    model.summary()
    
    # Compile
    optimizer = Adam(learning_rate=learning_rate)
    loss = MSE()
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
    y_pred_norm = model.predict(X_test)
    y_pred = y_pred_norm * y_std + y_mean
    y_test_denorm = y_test * y_std + y_mean
    
    mse = np.mean((y_pred - y_test_denorm) ** 2)
    mae = np.mean(np.abs(y_pred - y_test_denorm))
    r2 = 1 - np.sum((y_test_denorm - y_pred) ** 2) / np.sum((y_test_denorm - np.mean(y_test_denorm)) ** 2)
    
    print("\n" + "=" * 60)
    print("Results")
    print("=" * 60)
    print(f"MSE: {mse:.6f}")
    print(f"MAE: {mae:.6f}")
    print(f"R² Score: {r2:.4f}")
    
    return model, history, X_test * X_std + X_mean, y_test_denorm, y_pred


def visualize_regression(X_test, y_test, y_pred, history, data_type, save_plots=False):
    """Visualize regression results."""
    try:
        import matplotlib.pyplot as plt
        from visualizations import plot_training_history
    except ImportError:
        print("Visualization requires matplotlib.")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Training history
    epochs = range(1, len(history['loss']) + 1)
    axes[0].plot(epochs, history['loss'], 'b-', label='Training Loss', linewidth=2)
    if 'val_loss' in history:
        axes[0].plot(epochs, history['val_loss'], 'r--', label='Validation Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss (MSE)', fontsize=12)
    axes[0].set_title('Training Progress', fontsize=14)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Predictions vs Actual
    if X_test.shape[1] == 1:
        # 1D case
        sort_idx = np.argsort(X_test.flatten())
        axes[1].scatter(X_test.flatten(), y_test.flatten(), alpha=0.5, label='Actual', s=20)
        axes[1].plot(X_test[sort_idx].flatten(), y_pred[sort_idx].flatten(), 'r-', 
                    label='Predicted', linewidth=2)
        axes[1].set_xlabel('X', fontsize=12)
        axes[1].set_ylabel('Y', fontsize=12)
    else:
        # Multi-dimensional: scatter plot
        axes[1].scatter(y_test.flatten(), y_pred.flatten(), alpha=0.5, s=20)
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        axes[1].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Fit')
        axes[1].set_xlabel('Actual', fontsize=12)
        axes[1].set_ylabel('Predicted', fontsize=12)
    
    axes[1].set_title(f'{data_type.capitalize()} Function Approximation', fontsize=14)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_plots:
        plt.savefig(f'regression_{data_type}.png', dpi=150, bbox_inches='tight')
        print(f"Figure saved to regression_{data_type}.png")
    else:
        plt.show()


if __name__ == "__main__":
    # Sine wave regression
    print("\n" + "=" * 60)
    print("Sine Wave Regression")
    print("=" * 60)
    model_sin, history_sin, X_test_sin, y_test_sin, y_pred_sin = train_regression(
        data_type='sin',
        hidden_sizes=[32, 32],
        epochs=200,
        learning_rate=0.01
    )
    
    # Polynomial regression
    print("\n" + "=" * 60)
    print("Polynomial Regression")
    print("=" * 60)
    model_poly, history_poly, X_test_poly, y_test_poly, y_pred_poly = train_regression(
        data_type='polynomial',
        hidden_sizes=[32, 16],
        epochs=200,
        learning_rate=0.01
    )
    
    # Multivariate regression
    print("\n" + "=" * 60)
    print("Multivariate Regression")
    print("=" * 60)
    model_multi, history_multi, X_test_multi, y_test_multi, y_pred_multi = train_regression(
        data_type='multivariate',
        hidden_sizes=[64, 32],
        epochs=300,
        learning_rate=0.01
    )
    
    # Visualize
    try:
        visualize_regression(X_test_sin, y_test_sin, y_pred_sin, history_sin, 'sin', save_plots=False)
        visualize_regression(X_test_poly, y_test_poly, y_pred_poly, history_poly, 'polynomial', save_plots=False)
    except Exception as e:
        print(f"\nVisualization skipped: {e}")
    
    print("\n✓ Regression example completed successfully!")

