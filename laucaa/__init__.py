"""
Laucaa — Local AI Computation & Architecture Atelier

A pure-Python toolkit for understanding and building neural networks
from first principles on modest hardware.
"""

__version__ = "0.1.1"
__author__ = "aryasep-a"

from laucaa.nn.modules import Linear, ReLU, Sigmoid, Tanh, Softmax, Sequential
from laucaa.nn.losses import CrossEntropyLoss, MSELoss
from laucaa.optim.optimizers import SGD, Adam
from laucaa.data.datasets import make_moons, make_classification, DataLoader
from laucaa.utils.training import fit, evaluate, accuracy

__all__ = [
    "Linear",
    "ReLU",
    "Sigmoid",
    "Tanh",
    "Softmax",
    "Sequential",
    "CrossEntropyLoss",
    "MSELoss",
    "SGD",
    "Adam",
    "make_moons",
    "make_classification",
    "DataLoader",
    "fit",
    "evaluate",
    "accuracy",
]
