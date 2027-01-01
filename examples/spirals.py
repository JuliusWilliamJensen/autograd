"""Learns to tell three interleaved spirals apart. Run with python -m examples.spirals"""

import numpy as np

from autograd import Tensor
from autograd.data import batches
from autograd.nn import Linear, Sequential, cross_entropy
from autograd.optim import Adam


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
    x, y = spirals(300, rng)
    # tanh is almost linear for inputs this small and gets stuck with noisy batches
    model = Sequential(
        Linear(2, 32, rng), Tensor.relu, Linear(32, 32, rng), Tensor.relu, Linear(32, 3, rng)
    )
    opt = Adam(model.params(), lr=0.01)
    for epoch in range(1, 41):
        for bx, by in batches(x, y, 32, rng):
            opt.zero_grad()
            cross_entropy(model(Tensor(bx)), by).backward()
            opt.step()
        if epoch % 5 == 0:
            out = model(Tensor(x))
            loss = cross_entropy(out, y)
            accuracy = (out.data.argmax(axis=1) == y).mean()
            print(f"epoch {epoch:2}  loss {loss.data:.4f}  accuracy {accuracy:.0%}")


if __name__ == "__main__":
    main()
