"""Array views adapted from NumPy 2.4.4. See licenses/NUMPY.txt."""

# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# These functions use our array conversion and indexing. Subclass dispatch
# and the upstream decorators are outside the current array protocol.

from ._array import asarray
from ._construction import asanyarray

newaxis = None


# numpy/_core/shape_base.py
def atleast_1d(*arys):
    """Give scalars a length-one axis, leaving higher ranks unchanged."""
    if len(arys) == 1:
        result = asanyarray(arys[0])
        if result.ndim == 0:
            result = result.reshape(1)
        return result
    res = []
    for ary in arys:
        result = asarray(ary)
        if result.ndim == 0:
            result = result.reshape(1)
        res.append(result)
    return tuple(res)


def atleast_2d(*arys):
    """Turn vectors into row views."""
    res = []
    for ary in arys:
        ary = asanyarray(ary)
        if ary.ndim == 0:
            result = ary.reshape(1, 1)
        elif ary.ndim == 1:
            result = ary[newaxis, :]
        else:
            result = ary
        res.append(result)
    if len(res) == 1:
        return res[0]
    else:
        return tuple(res)


def atleast_3d(*arys):
    """Add singleton axes so each result has at least three dimensions."""
    res = []
    for ary in arys:
        ary = asanyarray(ary)
        if ary.ndim == 0:
            result = ary.reshape(1, 1, 1)
        elif ary.ndim == 1:
            result = ary[newaxis, :, newaxis]
        elif ary.ndim == 2:
            result = ary[:, :, newaxis]
        else:
            result = ary
        res.append(result)
    if len(res) == 1:
        return res[0]
    else:
        return tuple(res)


# numpy/lib/_twodim_base_impl.py
def fliplr(m):
    """Reverse the second axis as a view."""
    m = asarray(m)
    if m.ndim < 2:
        raise ValueError("Input must be >= 2-d.")
    return m[:, ::-1]


def flipud(m):
    """Reverse the first axis as a view."""
    m = asarray(m)
    if m.ndim < 1:
        raise ValueError("Input must be >= 1-d.")
    return m[::-1, ...]
