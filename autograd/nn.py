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


def cross_entropy(logits, labels):
    """Mean loss for a (batch, classes) tensor and one class index per row."""
    labels = np.asarray(labels)
    if labels.shape != logits.shape[:1]:
        raise ValueError(f"need one label per row, got {labels.shape} for {logits.shape}")
    # numpy would take -1 as the last class
    if (labels < 0).any():
        raise ValueError("labels can't be negative")
    rows = np.arange(len(labels))
    # shifting a row doesn't change its softmax, but keeps exp from overflowing
    z = logits.data - logits.data.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))

    def backward(g):
        d = np.exp(log_p)
        d[rows, labels] -= 1
        logits.grad += g * d / len(labels)

    return Tensor(-log_p[rows, labels].mean(), (logits,), backward)
