import numpy as np


class Optimizer:
    def __init__(self, params, lr):
        self.params = params
        self.lr = lr

    def zero_grad(self):
        for p in self.params:
            p.grad = np.zeros_like(p.data)


class SGD(Optimizer):
    def __init__(self, params, lr, momentum=0.0):
        super().__init__(params, lr)
        self.momentum = momentum
        self._velocity = [np.zeros_like(p.data) for p in params]

    def step(self):
        for i, p in enumerate(self.params):
            self._velocity[i] = self.momentum * self._velocity[i] + p.grad
            p.data = p.data - self.lr * self._velocity[i]


class Adam(Optimizer):
    def __init__(self, params, lr=0.001, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(params, lr)
        self.betas = betas
        self.eps = eps
        self._steps = 0
        self._mean = [np.zeros_like(p.data) for p in params]
        self._square = [np.zeros_like(p.data) for p in params]

    def step(self):
        b1, b2 = self.betas
        self._steps += 1
        # both averages start at zero and would be too small early on
        fix1 = 1 - b1**self._steps
        fix2 = 1 - b2**self._steps
        for i, p in enumerate(self.params):
            self._mean[i] = b1 * self._mean[i] + (1 - b1) * p.grad
            self._square[i] = b2 * self._square[i] + (1 - b2) * p.grad**2
            scale = np.sqrt(self._square[i] / fix2) + self.eps
            p.data = p.data - self.lr * self._mean[i] / fix1 / scale
