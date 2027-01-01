"""Ordering, indirect sorting and selection over individual array axes.

sort_complex and digitize are adapted from NumPy 2.4.4,
numpy/lib/_function_base_impl.py. See licenses/NUMPY.txt.
Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
SPDX-License-Identifier: BSD-3-Clause
"""

import operator

from ._array import asarray, ndarray
from ._axes import normalize_axis_index
from ._dtype import result_type
from ._layout import compact_strides, offsets
from ._selection import _values, _writable
from ._time import NAT
from ._ufunc import finish


def _complex_key(z):
    # Finite pairs precede imag-only NaN, real-only NaN, then two NaNs.
    rn, im = z.real != z.real, z.imag != z.imag
    return (2 * rn + im, 0 if rn else z.real, 0 if im else z.imag)


def order_key(dt, order=None):
    if dt.fields is not None:
        names = (
            [] if order is None else [order] if isinstance(order, str) else list(order)
        )
        if len(set(names)) != len(names) or any(n not in dt.fields for n in names):
            raise ValueError("unknown or duplicate field name")
        names.extend(n for n in dt.names if n not in names)
        fields = [(dt.names.index(n), order_key(dt.fields[n][0])) for n in names]
        return lambda record: tuple(key(record[i]) for i, key in fields)
    if order is not None:
        raise ValueError("cannot specify order for an array without fields")
    if dt.subdtype:
        key = order_key(dt.base)
        return lambda values: tuple(key(x) for x in values)
    if dt.kind == "T" and hasattr(dt, "na_object"):

        def string_key(x):
            if dt.matches_na(x) and not isinstance(x, str):
                if not dt.nan_like():
                    raise ValueError("Cannot compare null that is not a nan-like value")
                return (True, "")
            return (False, x)

        return string_key
    if dt.kind == "c":
        return _complex_key
    if dt.kind == "f":
        return lambda x: (True, 0) if x != x else (False, x)
    if dt.kind in "mM":
        return lambda x: (x == NAT, x)
    return lambda x: x


def _merge(keys):
    """Bottom-up stable merges of source positions. Take the left on ties."""
    n = len(keys)
    order = list(range(n))
    temp = [0] * n
    width = 1
    while width < n:
        for start in range(0, n, 2 * width):
            mid, end = min(start + width, n), min(start + 2 * width, n)
            left, right = start, mid
            for dest in range(start, end):
                if right < end and (
                    left >= mid or keys[order[right]] < keys[order[left]]
                ):
                    temp[dest] = order[right]
                    right += 1
                else:
                    temp[dest] = order[left]
                    left += 1
        order, temp = temp, order
        width *= 2
    return order


def _heap(order, keys, start, stop):
    """Order a subrange in place with a max heap."""

    def sink(root, size):
        saved = order[start + root]
        while 2 * root + 1 < size:
            child = 2 * root + 1
            if (
                child + 1 < size
                and keys[order[start + child]] < keys[order[start + child + 1]]
            ):
                child += 1
            if not keys[saved] < keys[order[start + child]]:
                break
            order[start + root] = order[start + child]
            root = child
        order[start + root] = saved

    n = stop - start
    for i in range(n // 2 - 1, -1, -1):
        sink(i, n)
    for i in range(n - 1, 0, -1):
        order[start], order[start + i] = order[start + i], order[start]
        sink(0, i)


def _split(order, keys, lo, hi):
    """Group positions below, equal to and above a median-of-three pivot."""
    a, b, c = keys[order[lo]], keys[order[(lo + hi) // 2]], keys[order[hi - 1]]
    if b < a:
        a, b = b, a
    if c < b:
        b = a if c < a else c
    i = lo
    while i < hi:
        key = keys[order[i]]
        if key < b:
            order[lo], order[i] = order[i], order[lo]
            lo += 1
            i += 1
        elif b < key:
            hi -= 1
            order[hi], order[i] = order[i], order[hi]
        else:
            i += 1
    return lo, hi


def _permutation(keys, kind, ranks=None):
    """Skip partition ranges containing no requested rank. Bound quicksort depth."""
    if kind == "stable":
        return _merge(keys)
    n = len(keys)
    order = list(range(n))
    if kind == "heap":
        _heap(order, keys, 0, n)
        return order
    todo = [(0, n, 2 * n.bit_length(), ranks)]
    while todo:
        lo, hi, depth, targets = todo.pop()
        if hi - lo < 2 or (targets is not None and not targets):
            continue
        if depth == 0:
            _heap(order, keys, lo, hi)
        elif hi - lo <= 16 and targets is None:
            for i in range(lo + 1, hi):
                j, saved = i, order[i]
                while j > lo and keys[saved] < keys[order[j - 1]]:
                    order[j] = order[j - 1]
                    j -= 1
                order[j] = saved
        else:
            left, right = _split(order, keys, lo, hi)
            lower = upper = None
            if targets is not None:
                lower = [r for r in targets if r < left]
                upper = [r for r in targets if r >= right]
            todo.append((lo, left, depth - 1, lower))
            todo.append((right, hi, depth - 1, upper))
    return order


def _kind(kind, stable):
    if kind is None:
        return "stable" if stable else "quick"
    if stable is not None:
        raise ValueError("`kind` and keyword parameters can't be provided at the same time")
    if not isinstance(kind, str):
        raise TypeError("sort kind must be a string")
    mode = {"q": "quick", "h": "heap", "m": "stable", "s": "stable"}.get(
        kind[:1].lower()
    )
    if mode is None:
        raise ValueError("invalid sort kind")
    return mode


def _ranks(kth, n):
    ks = asarray(kth)
    if ks.ndim > 1 or ks.dtype.kind == "b":
        raise ValueError("partition ranks must be scalar integers or an integer vector")
    if ks.dtype.kind not in "iu":
        raise TypeError("partition index must be an integer")
    if n == 0:
        return []
    result = []
    for k in _values(ks):
        if not -n <= k < n:
            raise ValueError(f"kth(={k}) out of bounds ({n})")
        result.append(k % n)
    return result


def _rows(a, axis):
    shape = a.shape[:axis] + a.shape[axis + 1 :]
    steps = a._strides[:axis] + a._strides[axis + 1 :]
    step = a._strides[axis]
    for start in offsets(shape, steps, a._offset):
        yield [start + i * step for i in range(a.shape[axis])]


def _empty_like_layout(a):
    # Keep the relative stride order of transposed and reversed inputs.
    result = ndarray(a.shape, a.dtype)
    if result.size:
        result._strides = compact_strides(a.shape, a._strides)
    return result


def _arrange(a, axis, kind, order, *, indirect=False, inplace=False, kth=None):
    a = asarray(a)
    if inplace:
        _writable(a)
        axis = operator.index(axis)
    if axis is None or indirect and a.ndim == 0:
        a = a.ravel()
        if axis is None:
            axis = 0
    axis = normalize_axis_index(axis, a.ndim)
    key = order_key(a.dtype, order)
    ranks = _ranks(kth, a.shape[axis]) if kind == "select" else None
    if inplace:
        result = a
    elif indirect:
        result = ndarray(a.shape, int)
    else:
        result = _empty_like_layout(a)
    for src, dst in zip(_rows(a, axis), _rows(result, axis), strict=True):
        values = [a._storage[pos] for pos in src]
        indices = _permutation([key(x) for x in values], kind, ranks)
        for pos, i in zip(dst, indices, strict=True):
            result._storage[pos] = i if indirect else values[i]
    if not inplace:
        return result


def sort(a, axis=-1, kind=None, order=None, *, stable=None):
    result = _arrange(a, axis, _kind(kind, stable), order)
    return a.__array_wrap__(result) if isinstance(a, ndarray) else result


def argsort(a, axis=-1, kind=None, order=None, *, stable=None):
    return _arrange(a, axis, _kind(kind, stable), order, indirect=True)


def _partition(a, kth, axis, kind, order, *, indirect=False, inplace=False):
    if not isinstance(kind, str):
        raise TypeError("selection kind must be a string")
    if kind != "introselect":
        raise ValueError("selection kind must be introselect")
    return _arrange(
        a, axis, "select", order, indirect=indirect, inplace=inplace, kth=kth
    )


def partition(a, kth, axis=-1, kind="introselect", order=None):
    result = _partition(a, kth, axis, kind, order)
    return a.__array_wrap__(result) if isinstance(a, ndarray) else result


def argpartition(a, kth, axis=-1, kind="introselect", order=None):
    return _partition(a, kth, axis, kind, order, indirect=True)


def lexsort(keys, axis=-1):
    try:
        arrays = [asarray(k) for k in keys]
    except TypeError:
        raise TypeError("expected a sequence of keys") from None
    if not arrays:
        raise TypeError("at least one sort key is required")
    shape = arrays[0].shape
    if any(a.shape != shape for a in arrays):
        raise ValueError("all keys must have the same shape")
    result = ndarray(shape, int)
    if not shape:
        normalize_axis_index(axis, 1)
        return result[()]
    axis = normalize_axis_index(axis, len(shape))
    arrays.reverse()
    columns = [order_key(a.dtype) for a in arrays]
    streams = [_rows(a, axis) for a in arrays]
    for dest, *rows in zip(_rows(result, axis), *streams, strict=True):
        entries = [
            tuple(
                key(a._storage[row[i]])
                for key, a, row in zip(columns, arrays, rows, strict=True)
            )
            for i in range(shape[axis])
        ]
        for j, value in zip(dest, _merge(entries), strict=True):
            result._storage[j] = value
    return result


def searchsorted(a, v, side="left", sorter=None):
    """Locate insertion points by binary search through optional indirection."""
    a = asarray(a)
    if a.ndim != 1:
        raise ValueError("searchsorted requires a one-dimensional array")
    if side not in ("left", "right"):
        raise ValueError("side must be left or right")
    if sorter is not None:
        sorter = asarray(sorter)
        if sorter.dtype.kind not in "iu":
            raise TypeError("sorter must contain integers")
        if sorter.ndim != 1 or sorter.size != a.size:
            raise ValueError("sorter must be a vector of the same size as a")
    if (
        a.dtype.fields
        and not isinstance(v, (tuple, list, ndarray))
        and not getattr(getattr(v, "dtype", None), "fields", None)
    ):
        raise TypeError("cannot compare a record with a scalar")
    values = asarray(v, a.dtype if a.dtype.fields else None)
    dt = result_type(a, values)
    a, values = a.astype(dt, copy=False), values.astype(dt, copy=False)
    key = order_key(dt)
    result = ndarray(values.shape, int)
    for i, value in enumerate(_values(values)):
        needle = key(value)
        lo, hi = 0, a.size
        while lo < hi:
            mid = (lo + hi) // 2
            j = (
                mid
                if sorter is None
                else sorter._storage[sorter._offset + mid * sorter._strides[0]]
            )
            if not 0 <= j < a.size:
                raise ValueError("sorter index out of range")
            item = key(a._storage[a._offset + j * a._strides[0]])
            if item < needle if side == "left" else not needle < item:
                lo = mid + 1
            else:
                hi = mid
        result._storage[i] = lo
    return finish(result)


# numpy/lib/_function_base_impl.py
def sort_complex(a):
    b = sort(a)
    if b.dtype.kind == "c":
        return b
    if b.dtype.char in "bhBH":
        return b.astype("F")
    return b.astype("G" if b.dtype.char == "g" else "D")


def digitize(x, bins, right=False):
    x, bins = asarray(x), asarray(bins)
    if x.dtype.kind == "c":
        raise TypeError("x may not be complex")
    if bins.ndim != 1:
        raise ValueError("bins must be one-dimensional")
    increasing = decreasing = True
    for i in range(1, bins.size):
        a, b = bins.item(i - 1), bins.item(i)
        if a < b:
            decreasing = False
        if b < a:
            increasing = False
    if not increasing and not decreasing:
        raise ValueError("bins must be monotonically increasing or decreasing")
    side = "left" if right else "right"
    if not increasing:
        return len(bins) - searchsorted(bins[::-1], x, side=side)
    return searchsorted(bins, x, side=side)
