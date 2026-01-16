"""
Neural Network from Scratch - A modular deep learning library built with NumPy.

This library provides a complete implementation of neural networks using only NumPy,
demonstrating the fundamental concepts of deep learning.

Author: Neural Network Project
"""

from nn.model import Sequential
from nn.layers import Dense, Dropout, BatchNorm
from nn.activations import ReLU, Sigmoid, Tanh, Softmax, LeakyReLU
from nn.losses import MSE, BinaryCrossEntropy, CategoricalCrossEntropy
from nn.optimizers import SGD, Adam, RMSprop
from nn.initializers import XavierInitializer, HeInitializer, RandomInitializer

__version__ = "1.0.0"
__all__ = [
    "Sequential",
    "Dense",
    "Dropout",
    "BatchNorm",
    "ReLU",
    "Sigmoid",
    "Tanh",
    "Softmax",
    "LeakyReLU",
    "MSE",
    "BinaryCrossEntropy",
    "CategoricalCrossEntropy",
    "SGD",
    "Adam",
    "RMSprop",
    "XavierInitializer",
    "HeInitializer",
    "RandomInitializer",
]

