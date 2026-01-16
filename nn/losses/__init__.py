"""
Losses module - Contains all loss function implementations.
"""

from nn.losses.base import Loss
from nn.losses.mse import MSE
from nn.losses.cross_entropy import BinaryCrossEntropy, CategoricalCrossEntropy

__all__ = ["Loss", "MSE", "BinaryCrossEntropy", "CategoricalCrossEntropy"]

