# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Legacy matrix constructors and rectangular tiling."""

import sys

np = sys.modules[__package__]
asmatrix = np.asmatrix
asanyarray = np.asanyarray
__all__ = ["rand", "randn", "repmat", *np.__all__]


def __getattr__(name):
    if name in np.__all__:
        return getattr(np, name)
    raise AttributeError(name)


def empty(shape, dtype=None, order="C"):
    return asmatrix(np.empty(shape, dtype, order))


def ones(shape, dtype=None, order="C"):
    return asmatrix(np.ones(shape, dtype or float, order))


def zeros(shape, dtype=None, order="C"):
    return asmatrix(np.zeros(shape, dtype, order))


def identity(n, dtype=None):
    return asmatrix(np.identity(n, dtype))


# numpy/matlib.py
def rand(*args):
    """Return a matrix of random values with given shape."""
    if isinstance(args[0], tuple):
        args = args[0]
    return asmatrix(np.random.rand(*args))


def randn(*args):
    """Return a random matrix with data from the "standard normal" distribution."""
    if isinstance(args[0], tuple):
        args = args[0]
    return asmatrix(np.random.randn(*args))


def repmat(a, m, n):
    """Repeat a 0-D to 2-D array or matrix MxN times."""
    a = asanyarray(a)
    ndim = a.ndim
    if ndim == 0:
        origrows, origcols = (1, 1)
    elif ndim == 1:
        origrows, origcols = (1, a.shape[0])
    else:
        origrows, origcols = a.shape
    rows = origrows * m
    cols = origcols * n
    c = a.reshape(1, a.size).repeat(m, 0).reshape(rows, origcols).repeat(n, 0)
    return c.reshape(rows, cols)


def eye(n, M=None, k=0, dtype=float, order="C"):
    """Return a matrix with ones on the diagonal and zeros elsewhere."""
    return asmatrix(np.eye(n, M=M, k=k, dtype=dtype, order=order))
