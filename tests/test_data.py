import unittest

import numpy as np

from autograd.data import batches


class BatchesTest(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(20).reshape(10, 2)
        self.y = np.arange(10)

    def test_every_row_once_with_its_label(self):
        seen = []
        for x, y in batches(self.x, self.y, 4, np.random.default_rng(0)):
            np.testing.assert_array_equal(x[:, 0], 2 * y)
            seen.extend(y)
        self.assertEqual(sorted(seen), list(range(10)))

    def test_last_batch_is_smaller(self):
        sizes = [len(y) for _, y in batches(self.x, self.y, 4, np.random.default_rng(0))]
        self.assertEqual(sizes, [4, 4, 2])

    def test_new_order_every_epoch(self):
        rng = np.random.default_rng(0)
        first, second = (next(batches(self.x, self.y, 10, rng))[1] for _ in range(2))
        self.assertFalse(np.array_equal(first, second))

    def test_lengths_must_match(self):
        with self.assertRaises(ValueError):
            next(batches(self.x, self.y[:-1], 4, np.random.default_rng(0)))


if __name__ == "__main__":
    unittest.main()
