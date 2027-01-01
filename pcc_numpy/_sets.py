"""Membership masks and distinct values using Python indexing and sorting.

Adapted from NumPy 2.4.4, numpy/lib/_arraysetops_impl.py.
Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
SPDX-License-Identifier: BSD-3-Clause. See licenses/NUMPY.txt.
"""

from typing import NamedTuple

from ._array import asarray, ndarray
from ._axes import normalize_axis_index
from ._dtype import result_type
from ._join import concatenate
from ._layout import c_strides
from ._manipulation import moveaxis
from ._selection import _values, take
from ._sorting import _merge, order_key, searchsorted
from ._time import NAT


def _missing(value, dt):
    if dt.kind == "T" and hasattr(dt, "na_object"):
        return value is dt.na_object
    if dt.kind in "mM":
        return value == NAT
    return dt.kind in "fc" and value != value


def unique(
    ar,
    return_index=False,
    return_inverse=False,
    return_counts=False,
    axis=None,
    *,
    equal_nan=True,
    sorted=True,
):
    """Find distinct values or slices and optionally describe their source positions."""
    a = asarray(ar)
    key = order_key(a.dtype)
    if axis is not None:
        if not hasattr(axis, "__index__"):
            raise TypeError("integer argument expected")
        axis = normalize_axis_index(axis, a.ndim)
        if a.ndim == 1:
            axis = None
    if (
        axis is None
        and not return_index
        and not return_inverse
        and type(ar) is ndarray
        and a.dtype.kind in "iu"
        and a.itemsize <= 2
        and a._storage.typed is not None
        and a.flags.c_contiguous
        and a.size >= 1 << (8 * a.itemsize)
    ):
        # Bounded integer ranges have a compact histogram. This keeps the
        # workspace independent of the length of a large sample vector.
        bins = 1 << (8 * a.itemsize)
        base = -bins // 2 if a.dtype.kind == "i" else 0
        histogram = [0] * bins
        for value in a._storage.typed[a._offset : a._offset + a.size]:
            histogram[value - base] += 1
        indices = [k for k, n in enumerate(histogram) if n]
        result = asarray([k + base for k in indices], dtype=a.dtype)
        if return_counts:
            return result, asarray([histogram[k] for k in indices], dtype=int)
        return result
    if axis is None:
        values = list(_values(a))
        if a.dtype.kind == "T" and hasattr(a.dtype, "na_object"):
            if sorted and a.dtype.na_object is None and None in values:
                raise ValueError("Cannot compare null strings")
            keys = [
                (x is a.dtype.na_object, "" if x is a.dtype.na_object else x)
                for x in values
            ]
        elif hasattr(ar, "_mask"):
            flags = ar.mask.ravel().tolist()
            keys = [(m, None if m else key(x)) for m, x in zip(flags, values)]
        else:
            keys = [key(x) for x in values]
        inverse_shape = a.shape
    else:
        axis = normalize_axis_index(axis, a.ndim)
        if a.dtype.hasobject and a.ndim > 1:
            raise TypeError("the axis argument is unavailable for object arrays")
        front = moveaxis(a, axis, 0)
        values = [tuple(_values(front[i, ...])) for i in range(len(front))]
        keys = [tuple(key(x) for x in row) for row in values]
        inverse_shape = (len(values),)
    permutation = _merge(keys)
    first, counts = [], []
    inverse = ndarray(inverse_shape, int) if return_inverse else None
    for i in permutation:
        same = False
        if first:
            prev, current = values[first[-1]], values[i]
            if axis is None:
                if hasattr(ar, "_mask") and (flags[i] or flags[first[-1]]):
                    same = flags[i] and flags[first[-1]]
                elif _missing(current, a.dtype):
                    same = equal_nan and _missing(prev, a.dtype)
                else:
                    same = current == prev
            else:
                same = all(
                    x == y and not _missing(x, a.dtype)
                    for x, y in zip(prev, current, strict=True)
                )
        if not same:
            first.append(i)
            counts.append(0)
        counts[-1] += 1
        if return_inverse:
            inverse._storage[i] = len(first) - 1
    if (
        not sorted
        and axis is None
        and not (return_index or return_counts or return_inverse)
    ):
        first = [first[j] for j in _merge(first)]
    indices = asarray(first, int)
    if axis is None:
        distinct = take(a, indices)
    else:
        # The selected slices occupy consecutive rows before restoring the axis.
        distinct = take(front, indices, axis=0)
        if not distinct.size and distinct.ndim > 1:
            distinct._strides = c_strides(distinct.shape)
        distinct = moveaxis(distinct, 0, axis)
    if hasattr(ar, "_mask"):
        from .ma import MaskedArray

        distinct = MaskedArray(distinct, mask=take(ar.mask, indices, axis=axis))
    elif (
        isinstance(ar, ndarray)
        and type(ar) is not ndarray
        and type(ar).__getitem__ is ndarray.__getitem__
    ):
        distinct = ar.__array_wrap__(distinct)
    result = [distinct]
    if return_index:
        result.append(indices)
    if return_inverse:
        result.append(inverse)
    if return_counts:
        result.append(asarray(counts, int))
    return tuple(result) if len(result) > 1 else distinct


class UniqueAllResult(NamedTuple):
    values: ndarray
    indices: ndarray
    inverse_indices: ndarray
    counts: ndarray


class UniqueCountsResult(NamedTuple):
    values: ndarray
    counts: ndarray


class UniqueInverseResult(NamedTuple):
    values: ndarray
    inverse_indices: ndarray


def unique_all(x):
    result = unique(
        x, return_index=True, return_inverse=True, return_counts=True, equal_nan=False
    )
    return UniqueAllResult(*result)


def unique_counts(x):
    result = unique(
        x, return_index=False, return_inverse=False, return_counts=True, equal_nan=False
    )
    return UniqueCountsResult(*result)


def unique_inverse(x):
    result = unique(
        x, return_index=False, return_inverse=True, return_counts=False, equal_nan=False
    )
    return UniqueInverseResult(*result)


def unique_values(x):
    return unique(
        x,
        return_index=False,
        return_inverse=False,
        return_counts=False,
        equal_nan=False,
        sorted=False,
    )


def isin(element, test_elements, assume_unique=False, invert=False, *, kind=None):
    """Return a membership mask with the same shape as element."""
    if kind not in (None, "sort", "table"):
        raise ValueError("kind must be None, 'sort' or 'table'")
    a, b = asarray(element), asarray(test_elements).ravel()
    result = ndarray(a.shape, bool)
    integers = a.dtype.kind in "biu" and b.dtype.kind in "biu"
    if kind == "table" and not integers:
        raise ValueError("table lookup requires integer or boolean arrays")
    if integers and kind != "sort":
        # Sparse integer lookup also bounds storage for widely spaced values.
        table = set(_values(b))
        if kind == "table" and table and b.dtype.kind in "iu":
            from ._dtype import iinfo

            if max(table) - min(table) > iinfo(b.dtype).max:
                raise RuntimeError(
                    "The input range would exceed the maximum value of the integer dtype"
                )
        for i, value in enumerate(_values(a)):
            result._storage[i] = (value in table) != bool(invert)
        return result
    if (
        a.dtype.hasobject
        or b.dtype.hasobject
        or (a.dtype.kind in "SU") != (b.dtype.kind in "SU")
    ):
        candidates = list(_values(b))
        for i, value in enumerate(_values(a)):
            result._storage[i] = any(value == y for y in candidates) != bool(invert)
        return result
    dt = result_type(a, b)
    a = a.astype(dt, copy=False)
    b = b.astype(dt, copy=True)
    b.sort()
    locations = asarray(searchsorted(b, a))
    for i, (value, j) in enumerate(zip(_values(a), _values(locations), strict=True)):
        present = j < b.size and not _missing(value, dt) and b._storage[j] == value
        result._storage[i] = present != bool(invert)
    return result


def union1d(ar1, ar2):
    return unique(concatenate((ar1, ar2), axis=None))


def setdiff1d(ar1, ar2, assume_unique=False):
    left = asarray(ar1).ravel() if assume_unique else unique(ar1)
    return left[isin(left, ar2, assume_unique=True, invert=True)]


def setxor1d(ar1, ar2, assume_unique=False):
    a = setdiff1d(ar1, ar2, assume_unique)
    b = setdiff1d(ar2, ar1, assume_unique)
    result = concatenate((a, b))
    result.sort()
    return result


def intersect1d(ar1, ar2, assume_unique=False, return_indices=False):
    a, b = asarray(ar1).ravel(), asarray(ar2).ravel()
    dt = result_type(a, b)
    a, ia = unique(a.astype(dt, copy=False), return_index=True)
    b, ib = unique(b.astype(dt, copy=False), return_index=True)
    keep = isin(a, b, assume_unique=True)
    common = a[keep]
    if return_indices:
        return common, ia[keep], ib[searchsorted(b, common)]
    return common
