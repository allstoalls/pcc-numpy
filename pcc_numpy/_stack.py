# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause


from ._array import asarray
from ._axes import normalize_axis_index
from ._join import concatenate
from ._shape import atleast_1d, atleast_2d, atleast_3d, newaxis


# numpy/_core/shape_base.py
def vstack(tup, *, dtype=None, casting="same_kind"):
    """Stack arrays in sequence vertically (row wise)."""
    if not hasattr(tup, "__getitem__"):
        raise TypeError(
            "arrays to stack must be passed as a sequence type such as list or tuple"
        )
    arrs = atleast_2d(*tup)
    if not isinstance(arrs, tuple):
        arrs = (arrs,)
    return concatenate(arrs, 0, dtype=dtype, casting=casting)


def hstack(tup, *, dtype=None, casting="same_kind"):
    """Stack arrays in sequence horizontally (column wise)."""
    if not hasattr(tup, "__getitem__"):
        raise TypeError(
            "arrays to stack must be passed as a sequence type such as list or tuple"
        )
    arrs = atleast_1d(*tup)
    if not isinstance(arrs, tuple):
        arrs = (arrs,)
    # As a special case, dimension 0 of 1-dimensional arrays is "horizontal"
    if arrs and arrs[0].ndim == 1:
        return concatenate(arrs, 0, dtype=dtype, casting=casting)
    else:
        return concatenate(arrs, 1, dtype=dtype, casting=casting)


def stack(arrays, axis=0, out=None, *, dtype=None, casting="same_kind"):
    """Join a sequence of arrays along a new axis."""
    from ._classes import matrix

    if not hasattr(arrays, "__getitem__"):
        raise TypeError(
            "arrays to stack must be passed as a sequence type such as list or tuple"
        )
    arrays = tuple(arrays)
    if any(isinstance(x, matrix) for x in arrays):
        raise ValueError("shape too large to be a matrix")
    arrays = [asarray(arr) for arr in arrays]
    if not arrays:
        raise ValueError("need at least one array to stack")

    shapes = {arr.shape for arr in arrays}
    if len(shapes) != 1:
        raise ValueError("all input arrays must have the same shape")

    result_ndim = arrays[0].ndim + 1
    axis = normalize_axis_index(axis, result_ndim)

    sl = (slice(None),) * axis + (newaxis,)
    expanded_arrays = [arr[sl] for arr in arrays]
    return concatenate(
        expanded_arrays, axis=axis, out=out, dtype=dtype, casting=casting
    )


# numpy/lib/_shape_base_impl.py
def column_stack(tup):
    """Stack 1-D arrays as columns into a 2-D array."""
    if not hasattr(tup, "__getitem__"):
        raise TypeError(
            "arrays to stack must be passed as a sequence type such as list or tuple"
        )
    arrays = []
    for v in tup:
        arr = asarray(v)
        if arr.ndim < 2:
            arr = atleast_2d(arr).T
        arrays.append(arr)
    return concatenate(arrays, 1)


def dstack(tup):
    """Stack arrays in sequence depth wise (along third axis)."""
    if not hasattr(tup, "__getitem__"):
        raise TypeError(
            "arrays to stack must be passed as a sequence type such as list or tuple"
        )
    arrs = atleast_3d(*tup)
    if not isinstance(arrs, tuple):
        arrs = (arrs,)
    return concatenate(arrs, 2)
