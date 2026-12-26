import unittest

import numpy as np

from autograd import Tensor
from autograd.nn import Linear, Sequential
from autograd.optim import SGD


class LinearTest(unittest.TestCase):
    def test_forward(self):
        layer = Linear(2, 1, np.random.default_rng(0))
        layer.w.data[:] = [[2], [3]]
        layer.b.data[:] = 1
        np.testing.assert_allclose(layer(Tensor([[1, 1], [0, 2]])).data, [[6], [7]])

    def test_bias_grad_sums_over_the_batch(self):
        layer = Linear(2, 3, np.random.default_rng(0))
        layer(Tensor(np.ones((4, 2)))).sum().backward()
        np.testing.assert_allclose(layer.b.grad, [4, 4, 4])

    def test_same_seed_same_weights(self):
        a, b = (Linear(3, 2, np.random.default_rng(1)) for _ in range(2))
        np.testing.assert_array_equal(a.w.data, b.w.data)


class SequentialTest(unittest.TestCase):
    def test_chains_layers_and_functions(self):
        rng = np.random.default_rng(0)
        first, second = Linear(2, 4, rng), Linear(4, 1, rng)
        model = Sequential(first, Tensor.tanh, second)
        x = Tensor([[1, -1]])
        np.testing.assert_allclose(model(x).data, second(first(x).tanh()).data)
        self.assertEqual(model.params(), [first.w, first.b, second.w, second.b])


class SGDTest(unittest.TestCase):
    def test_step(self):
        p = Tensor([1.0, 2.0])
        p.grad[:] = [10, -10]
        SGD([p], lr=0.1).step()
        np.testing.assert_allclose(p.data, [0, 3])

    def test_momentum_keeps_moving(self):
        p = Tensor(0.0)
        opt = SGD([p], lr=1, momentum=0.5)
        p.grad = np.array(1.0)
        opt.step()
        opt.step()
        self.assertAlmostEqual(float(p.data), -2.5)

    def test_zero_grad(self):
        p = Tensor([1.0, 2.0])
        (p * 3).sum().backward()
        SGD([p], lr=0.1).zero_grad()
        np.testing.assert_array_equal(p.grad, [0, 0])

    def test_learns_xor(self):
        rng = np.random.default_rng(0)
        model = Sequential(Linear(2, 8, rng), Tensor.tanh, Linear(8, 1, rng))
        opt = SGD(model.params(), lr=0.1, momentum=0.9)
        x = Tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
        y = np.array([[0], [1], [1], [0]])
        for _ in range(300):
            opt.zero_grad()
            ((model(x) - y) ** 2).mean().backward()
            opt.step()
        np.testing.assert_allclose(model(x).data, y, atol=0.05)


if __name__ == "__main__":
    unittest.main()
