"""Learns to tell two interleaved spirals apart. Run with python -m examples.spirals"""

import numpy as np

from autograd import Tensor
from autograd.nn import Linear, Sequential
from autograd.optim import SGD


def spirals(n, rng):
    t = np.linspace(0.5, 3 * np.pi, n)
    arm = np.stack([t * np.cos(t), t * np.sin(t)], axis=1) / 10
    x = np.concatenate([arm, -arm]) + rng.normal(0, 0.02, (2 * n, 2))
    y = np.concatenate([np.ones((n, 1)), -np.ones((n, 1))])
    return x, y


def main():
    rng = np.random.default_rng(0)
    x, y = spirals(100, rng)
    model = Sequential(
        Linear(2, 32, rng), Tensor.tanh, Linear(32, 32, rng), Tensor.tanh, Linear(32, 1, rng)
    )
    opt = SGD(model.params(), lr=0.05, momentum=0.9)
    for step in range(2001):
        opt.zero_grad()
        out = model(Tensor(x))
        loss = ((out - y) ** 2).mean()
        loss.backward()
        opt.step()
        if step % 250 == 0:
            accuracy = ((out.data > 0) == (y > 0)).mean()
            print(f"step {step:4}  loss {loss.data:.4f}  accuracy {accuracy:.0%}")


if __name__ == "__main__":
    main()
