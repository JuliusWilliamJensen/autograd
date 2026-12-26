import numpy as np


class Tensor:
    # makes ndarray + Tensor call our __radd__ instead of looping over elements
    __array_ufunc__ = None

    def __init__(self, data, parents=(), backward=None):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self._parents = parents
        self._backward = backward

    @property
    def shape(self):
        return self.data.shape

    def __repr__(self):
        return f"Tensor({self.data})"

    def __add__(self, other):
        other = wrap(other)

        def backward(g):
            self.grad += unbroadcast(g, self.shape)
            other.grad += unbroadcast(g, other.shape)

        return Tensor(self.data + other.data, (self, other), backward)

    def __mul__(self, other):
        other = wrap(other)

        def backward(g):
            self.grad += unbroadcast(g * other.data, self.shape)
            other.grad += unbroadcast(g * self.data, other.shape)

        return Tensor(self.data * other.data, (self, other), backward)

    def __pow__(self, n):
        def backward(g):
            self.grad += g * n * self.data ** (n - 1)

        return Tensor(self.data**n, (self,), backward)

    def __matmul__(self, other):
        # TODO: batches, only plain matrices for now
        if self.data.ndim != 2 or other.data.ndim != 2:
            raise ValueError(f"matmul needs two matrices, got {self.shape} and {other.shape}")

        def backward(g):
            self.grad += g @ other.data.T
            other.grad += self.data.T @ g

        return Tensor(self.data @ other.data, (self, other), backward)

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + -wrap(other)

    def __rsub__(self, other):
        return wrap(other) - self

    def __truediv__(self, other):
        return self * wrap(other) ** -1

    def __rtruediv__(self, other):
        return wrap(other) / self

    __radd__ = __add__
    __rmul__ = __mul__

    def sum(self):
        def backward(g):
            self.grad += g

        return Tensor(self.data.sum(), (self,), backward)

    def mean(self):
        return self.sum() / self.data.size

    def tanh(self):
        out = np.tanh(self.data)

        def backward(g):
            self.grad += g * (1 - out**2)

        return Tensor(out, (self,), backward)

    def relu(self):
        def backward(g):
            self.grad += g * (self.data > 0)

        return Tensor(np.maximum(self.data, 0), (self,), backward)

    def backward(self):
        if self.data.size != 1:
            raise ValueError(f"backward needs a single value, got shape {self.shape}")
        order = topo_order(self)
        # leaves keep adding up over calls, everything in between starts over
        for t in order:
            if t._backward:
                t.grad = np.zeros_like(t.data)
        self.grad = np.ones_like(self.data)
        for t in reversed(order):
            if t._backward:
                t._backward(t.grad)


def wrap(x):
    return x if isinstance(x, Tensor) else Tensor(x)


def unbroadcast(g, shape):
    """Sums a gradient over the axes numpy added or stretched."""
    g = g.sum(axis=tuple(range(g.ndim - len(shape))))
    stretched = tuple(i for i, n in enumerate(shape) if n == 1 and g.shape[i] != 1)
    return g.sum(axis=stretched, keepdims=True)


def topo_order(root):
    # not recursive, long training graphs would hit the recursion limit
    order, seen, stack = [], set(), [(root, False)]
    while stack:
        t, done = stack.pop()
        if done:
            order.append(t)
        elif id(t) not in seen:
            seen.add(id(t))
            stack.append((t, True))
            stack.extend((p, False) for p in t._parents)
    return order
