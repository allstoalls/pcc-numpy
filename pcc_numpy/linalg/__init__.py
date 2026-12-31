# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause


from .._array import asarray as _asarray
from .._grid import outer as _core_outer
from .._manipulation import matrix_transpose as _core_matrix_transpose
from .._manipulation import moveaxis as _moveaxis
from .._ops import matmul as _core_matmul
from .._ops import vecdot as _core_vecdot
from .._products import diagonal as _core_diagonal
from .._products import dot
from .._products import trace as _core_trace
from .._shape import atleast_2d
from .._tensor import tensordot as _core_tensordot

__all__ = [
    "LinAlgError",
    "diagonal",
    "matmul",
    "matrix_transpose",
    "multi_dot",
    "outer",
    "tensordot",
    "trace",
    "vecdot",
]


# numpy/linalg/_linalg.py
class LinAlgError(ValueError):
    """Generic Python-exception-derived object raised by linalg functions."""


def _assert_2d(*arrays):
    for a in arrays:
        if a.ndim != 2:
            raise LinAlgError(
                "%d-dimensional array given. Array must be two-dimensional" % a.ndim
            )


def outer(x1, x2, /):
    x1 = _asarray(x1)
    x2 = _asarray(x2)
    if x1.ndim != 1 or x2.ndim != 1:
        raise ValueError(
            "Input arrays must be one-dimensional, but they are "
            f"{x1.ndim=} and {x2.ndim=}."
        )
    return _core_outer(x1, x2, out=None)


def diagonal(x, /, *, offset=0):
    return _core_diagonal(x, offset, axis1=-2, axis2=-1)


def trace(x, /, *, offset=0, dtype=None):
    return _core_trace(x, offset, axis1=-2, axis2=-1, dtype=dtype)


def matmul(x1, x2, /):
    return _core_matmul(x1, x2)


def tensordot(x1, x2, /, *, axes=2):
    return _core_tensordot(x1, x2, axes=axes)


def matrix_transpose(x, /):
    return _core_matrix_transpose(x)


def vecdot(x1, x2, /, *, axis=-1):
    return _core_vecdot(_moveaxis(x1, axis, -1), _moveaxis(x2, axis, -1))


def multi_dot(arrays, *, out=None):
    """Evaluate a chain of products using a minimum-cost parenthesization."""
    n = len(arrays)
    # optimization only makes sense for len(arrays) > 2
    if n < 2:
        raise ValueError("Expecting at least two arrays.")
    elif n == 2:
        return dot(arrays[0], arrays[1], out=out)

    arrays = [_asarray(a) for a in arrays]

    # save original ndim to reshape the result array into the proper form later
    ndim_first, ndim_last = arrays[0].ndim, arrays[-1].ndim
    # Explicitly convert vectors to 2D arrays to keep the logic of the internal
    # _multi_dot_* functions as simple as possible.
    if arrays[0].ndim == 1:
        arrays[0] = atleast_2d(arrays[0])
    if arrays[-1].ndim == 1:
        arrays[-1] = atleast_2d(arrays[-1]).T
    _assert_2d(*arrays)

    # _multi_dot_three is much faster than _multi_dot_matrix_chain_order
    if n == 3:
        result = _multi_dot_three(arrays[0], arrays[1], arrays[2], out=out)
    else:
        order = _multi_dot_matrix_chain_order(arrays)
        result = _multi_dot(arrays, order, 0, n - 1, out=out)

    # return proper shape
    if ndim_first == 1 and ndim_last == 1:
        return result[0, 0]  # scalar
    elif ndim_first == 1 or ndim_last == 1:
        return result.ravel()  # 1-D
    else:
        return result


def _multi_dot_three(A, B, C, out=None):
    a0, a1b0 = A.shape
    b1c0, c1 = C.shape
    # cost1 = cost((AB)C) = a0*a1b0*b1c0 + a0*b1c0*c1
    cost1 = a0 * b1c0 * (a1b0 + c1)
    # cost2 = cost(A(BC)) = a1b0*b1c0*c1 + a0*a1b0*c1
    cost2 = a1b0 * c1 * (a0 + b1c0)

    if cost1 < cost2:
        return dot(dot(A, B), C, out=out)
    else:
        return dot(A, dot(B, C), out=out)


def _multi_dot_matrix_chain_order(arrays):
    """Use integer costs so choosing a split never requires floating point."""
    n = len(arrays)
    p = [a.shape[0] for a in arrays] + [arrays[-1].shape[1]]
    costs = [[0] * n for _ in range(n)]
    splits = {}
    for width in range(1, n):
        for i in range(n - width):
            j = i + width
            for k in range(i, j):
                cost = costs[i][k] + costs[k + 1][j] + p[i] * p[k + 1] * p[j + 1]
                if k == i or cost < costs[i][j]:
                    costs[i][j] = cost
                    splits[i, j] = k
    return splits


def _multi_dot(arrays, order, i, j, out=None):
    if i == j:
        # the initial call with non-None out should never get here
        assert out is None

        return arrays[i]
    else:
        return dot(
            _multi_dot(arrays, order, i, order[i, j]),
            _multi_dot(arrays, order, order[i, j] + 1, j),
            out=out,
        )
