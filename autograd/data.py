def batches(x, y, size, rng):
    """One epoch in random order. The last batch is smaller if size doesn't fit."""
    if len(x) != len(y):
        raise ValueError(f"need one label per row, got {len(y)} for {len(x)}")
    order = rng.permutation(len(x))
    for start in range(0, len(x), size):
        rows = order[start : start + size]
        yield x[rows], y[rows]
