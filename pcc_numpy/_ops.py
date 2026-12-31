"""Numeric loops over strided arrays. No external kernels or dispatch."""

from ._array import asarray, ndarray
from ._dtype import int64, promote, wrap_int64
from ._layout import broadcast_shape, broadcast_strides, offsets


def _binary(left, right, operation):
    a, b = asarray(left), asarray(right)
    shape = broadcast_shape(a.shape, b.shape)
    out = ndarray(shape, promote(a.dtype, b.dtype))
    a_steps = broadcast_strides(a.shape, a._strides, shape)
    b_steps = broadcast_strides(b.shape, b._strides, shape)
    a_indices = offsets(shape, a_steps, a._offset)
    b_indices = offsets(shape, b_steps, b._offset)
    integer = out.dtype == int64
    for k, (i, j) in enumerate(zip(a_indices, b_indices, strict=True)):
        value = operation(a._data[i], b._data[j])
        out._data[k] = wrap_int64(value) if integer else value
    return out if shape else out[()]


def add(left, right):
    return _binary(left, right, lambda x, y: x + y)


def multiply(left, right):
    return _binary(left, right, lambda x, y: x * y)


def matmul(left, right):
    """Multiply two matrices directly from their views, including negative strides."""
    a, b = asarray(left), asarray(right)
    if a.ndim != 2 or b.ndim != 2:
        raise NotImplementedError("matmul currently supports two matrices")
    rows, depth = a.shape
    if depth != b.shape[0]:
        raise ValueError("inner dimensions must match")
    cols = b.shape[1]
    out = ndarray((rows, cols), promote(a.dtype, b.dtype))
    integer = out.dtype == int64
    a_row, a_col = a._strides
    b_row, b_col = b._strides
    for i in range(rows):
        for j in range(cols):
            x = a._offset + i * a_row
            y = b._offset + j * b_col
            total = 0 if integer else 0.0
            for _ in range(depth):
                total += a._data[x] * b._data[y]
                x += a_col
                y += b_row
            out._data[i * cols + j] = wrap_int64(total) if integer else total
    return out
