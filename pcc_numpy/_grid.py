# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause


import operator

from ._array import arange, asarray, zeros
from ._indexing import diag_indices
from ._ops import multiply
from ._shape import newaxis


# numpy/_core/numeric.py
def indices(dimensions, dtype=int, sparse=False):
    """Return an array representing the indices of a grid."""
    dimensions = tuple(dimensions)
    N = len(dimensions)
    shape = (1,) * N
    if sparse:
        res = ()
    else:
        res = zeros((N,) + dimensions, dtype=dtype)
    for i, dim in enumerate(dimensions):
        idx = arange(dim, dtype=dtype).reshape(shape[:i] + (dim,) + shape[i + 1 :])
        if sparse:
            res = res + (idx,)
        else:
            res[i] = idx
    return res


def fromfunction(function, shape, *, dtype=float, like=None, **kwargs):
    """Construct an array by executing a function over each coordinate."""
    if like is not None:
        raise NotImplementedError("like dispatch is unavailable")

    args = indices(shape, dtype=dtype)
    return function(*args, **kwargs)


def outer(a, b, out=None):
    """Compute the outer product of two vectors."""
    a = asarray(a)
    b = asarray(b)

    result = multiply(a.ravel()[:, newaxis], b.ravel()[newaxis, :])
    if out is None:
        return result
    if out.shape != result.shape:
        raise ValueError("output array has the wrong shape")
    if out.dtype != result.dtype:
        raise NotImplementedError("outer requires a matching output dtype")
    out[...] = result
    return out


def identity(n, dtype=None, *, like=None):
    """Return the identity array."""
    if like is not None:
        raise NotImplementedError("like dispatch is unavailable")

    return eye(n, dtype=dtype)


# numpy/lib/_twodim_base_impl.py
def eye(N, M=None, k=0, dtype=float, order="C", *, device=None, like=None):
    """Return a 2-D array with ones on the diagonal and zeros elsewhere."""
    if like is not None:
        raise NotImplementedError("like dispatch is unavailable")
    if M is None:
        M = N

    if order != "C":
        raise NotImplementedError("eye currently supports C order")
    if device not in (None, "cpu"):
        raise ValueError("only the cpu device is available")
    m = zeros((N, M), dtype=float if dtype is None else dtype)
    if k >= M:
        return m
    # Ensure M and k are integers, so we don't get any surprise casting
    # results in the expressions `M-k` and `M+1` used below.  This avoids
    # a problem with inputs with type (for example) np.uint64.
    M = operator.index(M)
    k = operator.index(k)
    if k >= 0:
        i = k
    else:
        i = (-k) * M
    for pos in range(i, min(N, M - k) * M, M + 1):
        m[divmod(pos, M)] = 1
    return m


# numpy/lib/_index_tricks_impl.py
def diag_indices_from(arr):
    """Return the indices to access the main diagonal of an n-dimensional array."""

    if not arr.ndim >= 2:
        raise ValueError("input array must be at least 2-d")
    # For more than d=2, the strided formula is only valid for arrays with
    # all dimensions equal, so we check first.
    if len(set(arr.shape)) > 1:
        raise ValueError("All dimensions of input must be of equal length")

    return diag_indices(arr.shape[0], arr.ndim)
