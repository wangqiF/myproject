import numpy as np

def sigmoid(x: float | np.ndarray):
    return 1/(1 + np.exp(-x))

class Neuron:
    def __init__(self, weights, bias: float):
        self.weights = weights
        self.bias = bias
    def feedforward(self, inputs):
        total = np.dot(self.weights, inputs) + self.bias
        return float(sigmoid(total))