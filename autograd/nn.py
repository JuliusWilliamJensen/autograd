import numpy as np

from autograd.tensor import Tensor


class Linear:
    def __init__(self, n_in, n_out, rng):
        # Xavier, otherwise tanh saturates as layers get wider
        limit = np.sqrt(6 / (n_in + n_out))
        self.w = Tensor(rng.uniform(-limit, limit, (n_in, n_out)))
        self.b = Tensor(np.zeros(n_out))

    def __call__(self, x):
        return x @ self.w + self.b

    def params(self):
        return [self.w, self.b]


class Sequential:
    """Layers and plain functions like Tensor.tanh, applied in order."""

    def __init__(self, *steps):
        self.steps = steps

    def __call__(self, x):
        for step in self.steps:
            x = step(x)
        return x

    def params(self):
        return [p for step in self.steps if hasattr(step, "params") for p in step.params()]
