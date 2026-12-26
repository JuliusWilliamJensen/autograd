import unittest

import numpy as np

from autograd import Tensor


def numeric_grad(f, arrays, i, eps=1e-6):
    grad = np.zeros_like(arrays[i])
    for idx in np.ndindex(grad.shape):
        old = arrays[i][idx]
        arrays[i][idx] = old + eps
        up = f(*map(Tensor, arrays)).data
        arrays[i][idx] = old - eps
        down = f(*map(Tensor, arrays)).data
        arrays[i][idx] = old
        grad[idx] = (up - down) / (2 * eps)
    return grad


class TensorTest(unittest.TestCase):
    def check(self, f, *shapes):
        rng = np.random.default_rng(0)
        # away from 0, for relu and division
        arrays = [np.array(rng.uniform(0.5, 2, s) * rng.choice([-1, 1], s)) for s in shapes]
        tensors = [Tensor(a.copy()) for a in arrays]
        f(*tensors).backward()
        for i, t in enumerate(tensors):
            np.testing.assert_allclose(t.grad, numeric_grad(f, arrays, i), atol=1e-6)

    def test_arithmetic(self):
        self.check(lambda a, b: (a * b + a - b / a).sum(), (3, 2), (3, 2))
        self.check(lambda a: (2 - a + 1 / a).sum(), (4,))
        self.check(lambda a: (a**3).mean(), (2, 3))

    def test_broadcasting(self):
        self.check(lambda a, b: (a * b).sum(), (3, 4), (4,))
        self.check(lambda a, b: (a + b * a).sum(), (3, 1), (2, 1, 4))
        self.check(lambda a, b: (a * b).sum(), (), (2, 2))

    def test_matmul(self):
        self.check(lambda a, b: (a @ b).tanh().sum(), (2, 3), (3, 4))
        with self.assertRaises(ValueError):
            Tensor([1, 2]) @ Tensor([1, 2])

    def test_activations(self):
        self.check(lambda a: a.relu().sum(), (5,))
        self.check(lambda a: a.tanh().sum(), (5,))

    def test_shared_node(self):
        a = Tensor(3)
        b = a * a
        (b + b).backward()
        self.assertEqual(a.grad, 12)

    def test_leaf_grads_add_up(self):
        a = Tensor(2)
        out = (a * 3) * 1
        out.backward()
        out.backward()
        self.assertEqual(a.grad, 6)

    def test_ndarray_on_the_left(self):
        out = np.ones(3) * Tensor([1, 2, 3])
        self.assertIsInstance(out, Tensor)

    def test_long_graph(self):
        a = x = Tensor(1)
        for _ in range(5000):
            x = x + 1
        x.backward()
        self.assertEqual(a.grad, 1)

    def test_backward_needs_a_scalar(self):
        with self.assertRaises(ValueError):
            Tensor([1, 2]).backward()


if __name__ == "__main__":
    unittest.main()
