# autograd

A tiny reverse-mode autograd engine on top of numpy, to see what happens behind
`loss.backward()`.

    from autograd import Tensor

    w = Tensor([[0.5], [-1.0]])
    x = Tensor([[1.0, 2.0]])
    loss = ((x @ w).tanh() - 1) ** 2
    loss.backward()
    print(w.grad)

There is `+ - * / **`, `@` for matrices, `sum`, `mean`, `tanh` and `relu`, with
broadcasting. Gradients of leaves add up until you reset them.

`autograd.nn` has `Linear`, `Sequential` and `cross_entropy`, which takes raw
scores and class indices and does the softmax itself. `autograd.optim` has `SGD`
with momentum and `Adam`. A small network that learns to separate three spirals:

    python -m examples.spirals

Next up: training in mini-batches.

## Tests

    pip install -r requirements.txt
    python -m unittest

The gradients are checked against finite differences.

## License

MIT
