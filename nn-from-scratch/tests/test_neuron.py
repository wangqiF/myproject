import numpy as np
from nn_from_scratch.neuron import Neuron, sigmoid

def test_sigmoid_zero():
    assert np.isclose(sigmoid(0.0),0.5)

def test_neuron_feedforward():
    weights = np.array([0, 1])
    bias = 4
    n = Neuron(weights, bias)

    x = np.array([2, 3])
    assert np.isclose(n.feedforward(x), 0.9990889488, atol=1e-6)