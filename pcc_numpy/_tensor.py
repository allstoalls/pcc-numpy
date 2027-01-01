# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause


from ._array import asarray
from ._layout import size_of
from ._manipulation import expand_dims
from ._ops import multiply
from ._products import dot


# numpy/_core/numeric.py
def tensordot(a, b, axes=2):
    """Contract matching axes by grouping them into a matrix product."""
    try:
        iter(axes)
    except TypeError:
        axes_a = list(range(-axes, 0))
        axes_b = list(range(axes))
    else:
        axes_a, axes_b = axes
    try:
        na = len(axes_a)
        axes_a = list(axes_a)
    except TypeError:
        axes_a = [axes_a]
        na = 1
    try:
        nb = len(axes_b)
        axes_b = list(axes_b)
    except TypeError:
        axes_b = [axes_b]
        nb = 1

    if len(set(axes_a)) != len(axes_a):
        raise ValueError("duplicate axes are not allowed in tensordot")
    if len(set(axes_b)) != len(axes_b):
        raise ValueError("duplicate axes are not allowed in tensordot")

    a, b = asarray(a), asarray(b)
    as_ = a.shape
    nda = a.ndim
    bs = b.shape
    ndb = b.ndim
    equal = True
    if na != nb:
        equal = False
    else:
        for k in range(na):
            if as_[axes_a[k]] != bs[axes_b[k]]:
                equal = False
                break
            if axes_a[k] < 0:
                axes_a[k] += nda
            if axes_b[k] < 0:
                axes_b[k] += ndb
    if not equal:
        raise ValueError("shape-mismatch for sum")

    # Move the axes to sum over to the end of "a"
    # and to the front of "b"
    notin = [k for k in range(nda) if k not in axes_a]
    newaxes_a = notin + axes_a
    N2 = size_of(as_[axis] for axis in axes_a)
    newshape_a = (size_of(as_[ax] for ax in notin), N2)
    olda = [as_[axis] for axis in notin]

    notin = [k for k in range(ndb) if k not in axes_b]
    newaxes_b = axes_b + notin
    N2 = size_of(bs[axis] for axis in axes_b)
    newshape_b = (N2, size_of(bs[ax] for ax in notin))
    oldb = [bs[axis] for axis in notin]

    at = a.transpose(newaxes_a).reshape(newshape_a)
    bt = b.transpose(newaxes_b).reshape(newshape_b)
    res = dot(at, bt)
    return res.reshape(olda + oldb)


# numpy/lib/_shape_base_impl.py
def kron(a, b):
    """Interleave the dimensions of two arrays to form a Kronecker product."""
    from ._construction import asanyarray
    from ._classes import matrix

    matrix_result = isinstance(a, matrix) or isinstance(b, matrix)
    a, b = (asarray(x) if isinstance(x, matrix) else asanyarray(x) for x in (a, b))
    if a.ndim == 0 or b.ndim == 0:
        return multiply(a, b)
    nd = max(a.ndim, b.ndim)
    left = (1,) * (nd - a.ndim) + a.shape
    right = (1,) * (nd - b.ndim) + b.shape
    a = expand_dims(a.reshape(left), axis=tuple(range(1, nd * 2, 2)))
    b = expand_dims(b.reshape(right), axis=tuple(range(0, nd * 2, 2)))
    result = multiply(a, b).reshape(tuple(m * n for m, n in zip(left, right)))
    return result.view(matrix) if matrix_result else result
