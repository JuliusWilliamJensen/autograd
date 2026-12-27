"""Learns to tell three interleaved spirals apart. Run with python -m examples.spirals"""

import numpy as np

from autograd import Tensor
from autograd.nn import Linear, Sequential, cross_entropy
from autograd.optim import SGD


def spirals(n, rng):
    t = np.linspace(0.5, 3 * np.pi, n)
    arms = []
    for k in range(3):
        angle = t + k * 2 * np.pi / 3
        arms.append(np.stack([t * np.cos(angle), t * np.sin(angle)], axis=1) / 10)
    x = np.concatenate(arms) + rng.normal(0, 0.02, (3 * n, 2))
    return x, np.repeat(np.arange(3), n)


def main():
    rng = np.random.default_rng(0)
    x, y = spirals(100, rng)
    model = Sequential(
        Linear(2, 32, rng), Tensor.tanh, Linear(32, 32, rng), Tensor.tanh, Linear(32, 3, rng)
    )
    opt = SGD(model.params(), lr=0.2, momentum=0.9)
    for step in range(2001):
        opt.zero_grad()
        out = model(Tensor(x))
        loss = cross_entropy(out, y)
        loss.backward()
        opt.step()
        if step % 250 == 0:
            accuracy = (out.data.argmax(axis=1) == y).mean()
            print(f"step {step:4}  loss {loss.data:.4f}  accuracy {accuracy:.0%}")


if __name__ == "__main__":
    main()
