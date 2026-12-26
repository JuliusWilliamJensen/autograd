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

`autograd.nn` has `Linear` and `Sequential`, `autograd.optim` has `SGD` with
momentum. A small network that learns to separate two spirals:

    python -m examples.spirals

Next up: softmax with cross entropy, then Adam.

## Tests

    pip install -r requirements.txt
    python -m unittest

The gradients are checked against finite differences.

## License

MIT
