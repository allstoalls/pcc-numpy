"""Diagonal and triangular masks. Adapted from NumPy 2.4.4.

numpy/lib/_index_tricks_impl.py and numpy/lib/_twodim_base_impl.py.
Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
SPDX-License-Identifier: BSD-3-Clause. See licenses/NUMPY.txt.
"""

import operator

from ._array import asarray, ndarray, ones, zeros
from ._layout import c_strides
from ._selection import nonzero, put, where


def fill_diagonal(a, val, wrap=False):
    if a.ndim < 2:
        raise ValueError("array must be at least 2-d")
    end = a.size
    if a.ndim == 2:
        step = a.shape[1] + 1
        if not wrap:
            end = min(end, a.shape[1] ** 2)
    else:
        if len(set(a.shape)) != 1:
            raise ValueError("all dimensions must have equal length")
        step = sum(c_strides(a.shape))
    put(a, range(0, end, step), val)


def diag(v, k=0):
    v = asarray(v)
    if v.ndim == 1:
        return diagflat(v, k)
    if v.ndim == 2:
        return v.diagonal(k)
    raise ValueError("input must be one- or two-dimensional")


def diagflat(v, k=0):
    v = asarray(v).ravel()
    k = operator.index(k)
    n = len(v) + abs(k)
    result = ndarray((n, n), v.dtype)
    start = k if k >= 0 else -k * n
    for i in range(len(v)):
        result._storage[start + i * (n + 1)] = v._storage[v._offset + i * v._strides[0]]
    return result


def tri(N, M=None, k=0, dtype=float, *, like=None):
    if like is not None:
        raise NotImplementedError("like dispatch is unavailable")
    n = operator.index(N)
    m = n if M is None else operator.index(M)
    k = operator.index(k)
    result = zeros((n, m), dtype)
    one = result.dtype.convert(1)
    for i in range(n):
        for j in range(min(m, i + k + 1)):
            result._storage[i * m + j] = one
    return result


def _triangle(m, k, upper):
    a = asarray(m)
    if not a.ndim:
        raise TypeError("triangular arrays require at least one axis")
    rows = a.shape[-2] if a.ndim >= 2 else a.shape[0]
    mask = tri(rows, a.shape[-1], operator.index(k) - int(upper), dtype=bool)
    zero = zeros((), a.dtype)
    return where(mask, zero, a) if upper else where(mask, a, zero)


def tril(m, k=0):
    return _triangle(m, k, False)


def triu(m, k=0):
    return _triangle(m, k, True)


def mask_indices(n, mask_func, k=0):
    a = ones((n, n), dtype=int)
    return nonzero(mask_func(a, k))


def _triangle_indices(n, k, m, upper):
    n, k = operator.index(n), operator.index(k)
    m = n if m is None else operator.index(m)
    rows, cols = [], []
    for i in range(n):
        span = range(max(0, i + k), m) if upper else range(min(m, i + k + 1))
        rows.extend([i] * len(span))
        cols.extend(span)
    return asarray(rows, int), asarray(cols, int)


def tril_indices(n, k=0, m=None):
    return _triangle_indices(n, k, m, False)


def triu_indices(n, k=0, m=None):
    return _triangle_indices(n, k, m, True)


def tril_indices_from(arr, k=0):
    if arr.ndim != 2:
        raise ValueError("input array must be two-dimensional")
    return tril_indices(arr.shape[0], k=k, m=arr.shape[1])


def triu_indices_from(arr, k=0):
    if arr.ndim != 2:
        raise ValueError("input array must be two-dimensional")
    return triu_indices(arr.shape[0], k=k, m=arr.shape[1])
