# implement relu version from repo first. then add functionality for tanh

import random
from engine import Value

# a neuron combines weights and inputs and a bias to produce a single value
class Neuron:

    # neuron innately contains random weights and bias
    def __init__(self, numinputs):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(numinputs)]
        # Value(0) is a better choice for Relu
        self.b = Value(random.uniform(-1, 1))
        # self.nonlin = nonlin

    # calling a neuron on a list on inputs should produce a single value
    def __call__(self, x):
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        # out = act.relu() if self.nonlin else act
        out = act.tanh()
        return out

    # need parameters for training
    def parameters(self):
        return self.w + [self.b]

# layers are independent lists of neurons
class Layer:

    def __init__(self, numinputs, numneurons, **kwargs):
        self.neurons = [Neuron(numinputs, **kwargs) for _ in range(numneurons)]

    # calling a layer on inputs evaluates each neuron individually
    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        return [p for neuron in self.neurons for p in neuron.parameters()]

# an MLP is a cumulation on hidden layers and an output layer
class MLP:

    # layersz is a list specifying the number of neurons in each layer
    # just semantics. the call function is much more important to understand
    def __init__(self, numinputs, layersz):
        sizes = [numinputs] + layersz
        self.layers = [Layer(sizes[i], sizes[i+1]) for i in range(len(layersz))]

    def __call__(self, x):
        for layer in self.layers:
            # continuously update the inputs for the next layer
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
