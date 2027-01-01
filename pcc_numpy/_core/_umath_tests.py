"""Python dispatch and generalized-ufunc test helpers."""


def test_dispatch():
    from ._multiarray_umath import __cpu_dispatch__, __cpu_features__

    active = [name for name in reversed(__cpu_dispatch__) if __cpu_features__[name]]
    names = ["func_" + name for name in active] + ["func"]
    suffix = "_" + active[0] if active else ""
    return {
        "func": names[0],
        "var": "var" + suffix,
        "all": names,
        "func_xb": names[0] if active else "nobase",
        "var_xb": "var" + suffix if active else "nobase",
    }


def euclidean_pdist(a, out=None):
    """Pairwise distances along the last two axes, packed by upper triangle."""
    from .._array import asarray, empty
    from .._elementary import sqrt
    from .._layout import offsets

    a = asarray(a)
    if a.ndim < 2:
        raise ValueError("euclidean_pdist expects a matrix of points")
    n, width = a.shape[-2:]
    shape = a.shape[:-2] + (n * (n - 1) // 2,)
    if out is None or out.shape != shape:
        raise ValueError("incorrect output shape for pairwise distances")
    result = empty(shape, dtype="f" if a.dtype.char == "f" else "d")
    row, col = a._strides[-2:]
    data = a._storage
    pos = 0
    for base in offsets(a.shape[:-2], a._strides[:-2], a._offset):
        for i in range(n):
            left = base + i * row
            for j in range(i + 1, n):
                right = base + j * row
                square = 0.0
                for k in range(width):
                    difference = float(data[left + k * col]) - float(
                        data[right + k * col]
                    )
                    square += difference * difference
                result._storage[pos] = sqrt(square)
                pos += 1
    out[...] = result
    return out
