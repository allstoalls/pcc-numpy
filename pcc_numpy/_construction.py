# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Array layout, sequence construction and concatenation."""

import operator

from ._array import array, asarray, arange, ndarray
from ._axes import normalize_axis_index
from ._layout import c_strides, compact_strides, normalize_shape
from ._join import concatenate
from ._products import _contiguous
from ._selection import take


class Flags:
    def __init__(self, a):
        self._a = a

    @property
    def c_contiguous(self):
        return _contiguous(self._a)

    @property
    def f_contiguous(self):
        return _contiguous(self._a, True)

    @property
    def owndata(self):
        return self._a.base is None

    @property
    def aligned(self):
        if getattr(self._a, "_aligned", True) is False:
            return False
        alignment = self._a.dtype.alignment
        return not self._a._storage.offset % alignment and all(
            not s % alignment for s in self._a.strides
        )

    @property
    def writeable(self):
        if getattr(self._a, "_warn_on_write", False):
            import warnings

            warnings.warn(
                "Broadcast arrays will be read-only in a future release",
                FutureWarning,
                stacklevel=2,
            )
        return not self._a._storage.readonly

    @writeable.setter
    def writeable(self, value):
        self._a.setflags(write=value)

    def __setitem__(self, key, value):
        name = _flags.get(key.upper(), key.lower())
        if name == "writeable":
            self._a.setflags(write=value)
        elif name == "aligned":
            self._a.setflags(align=value)
        else:
            raise KeyError(key)

    contiguous = c_contiguous
    fortran = f_contiguous

    def __getitem__(self, name):
        name = _flags.get(name.upper(), name.lower())
        if name not in (
            "c_contiguous",
            "f_contiguous",
            "owndata",
            "aligned",
            "writeable",
        ):
            raise KeyError(name)
        return getattr(self, name)


_flags = dict(
    C="c_contiguous",
    CONTIGUOUS="c_contiguous",
    F="f_contiguous",
    FORTRAN="f_contiguous",
    A="aligned",
    W="writeable",
    O="owndata",
)


def arranged(a, order="K", dtype=None):
    if order not in ("K", "A", "C", "F"):
        raise ValueError("order must be C, F, A or K")
    result = ndarray(a.shape, a.dtype if dtype is None else dtype)
    if a.size:
        if order == "K":
            result._strides = compact_strides(a.shape, a._strides)
        elif order == "F" or order == "A" and isfortran(a):
            result._strides = c_strides(a.shape[::-1])[::-1]
    result[...] = a
    return result


def copy(a, order="K", subok=False):
    return arranged(asarray(a), order)


def isfortran(a):
    return a.flags.f_contiguous and not a.flags.c_contiguous


def asanyarray(a, dtype=None, order=None, *, device=None, copy=None, like=None):
    if device not in (None, "cpu"):
        raise ValueError("only the cpu device is supported")
    if like is not None:
        raise TypeError("like must implement array dispatch")
    return array(a, dtype, copy=copy, order=order or "K", subok=True)


def ascontiguousarray(a, dtype=None, *, like=None):
    return array(a, dtype, copy=None, order="C", ndmin=1)


def asfortranarray(a, dtype=None, *, like=None):
    return array(a, dtype, copy=None, order="F", ndmin=1)


def require(a, dtype=None, requirements=None, *, like=None):
    flags = {_flags.get(r.upper(), r.lower()) for r in (requirements or ())}
    convert = asarray if flags & {"e", "ensurearray"} else asanyarray
    flags.difference_update(("e", "ensurearray"))
    if {"f_contiguous", "c_contiguous"} <= flags:
        raise ValueError("cannot require both C and F order")
    order = "F" if "f_contiguous" in flags else "C" if "c_contiguous" in flags else "K"
    result = convert(a, dtype, order)
    if any(not result.flags[f] for f in flags):
        result = result.copy(order=order)
    return result


def concat(arrays, /, *, axis=0, out=None, dtype=None, casting="same_kind"):
    return concatenate(arrays, axis, out, dtype=dtype, casting=casting)


def permute_dims(x, axes):
    return asarray(x).transpose(axes)


def repeat(a, repeats, axis=None):
    a = asarray(a)
    if axis is None or not a.ndim:
        a = a.ravel()
        axis = 0 if axis is None else axis
    axis = normalize_axis_index(axis, a.ndim)
    counts = asarray(repeats)
    if counts.ndim > 1 or counts.size not in (1, a.shape[axis]):
        raise ValueError("repeats cannot be broadcast to the axis")
    indices = []
    for i in range(a.shape[axis]):
        n = operator.index(counts.item(i % counts.size))
        if n < 0:
            raise ValueError("negative repetitions are not allowed")
        indices.extend([i] * n)
    return take(a, indices, axis)


def tile(A, reps):
    if hasattr(A, "_mask"):
        from .ma import MaskedArray

        return MaskedArray(tile(A.data, reps), mask=tile(A._mask, reps))
    a = asarray(A)
    reps = (reps,) if isinstance(reps, int) else tuple(reps)
    reps = normalize_shape(reps)
    rank = max(a.ndim, len(reps))
    reps = (1,) * (rank - len(reps)) + reps
    a = a.reshape((1,) * (rank - a.ndim) + a.shape)
    result = ndarray(tuple(n * r for n, r in zip(a.shape, reps, strict=True)), a.dtype)
    if result.size:
        shape = tuple(x for pair in zip(reps, a.shape, strict=True) for x in pair)
        result.reshape(shape)[...] = a.reshape(
            tuple(x for n in a.shape for x in (1, n))
        )
    return result


def resize(a, new_shape):
    a = asarray(a).ravel()
    result = ndarray(normalize_shape(new_shape), a.dtype)
    if a.size:
        for i in range(result.size):
            result._storage[i] = a._storage[a._offset + i % a.size * a._strides[0]]
    return result


def block(arrays):
    """Join nested lists from the innermost (last) axis out."""
    ranks, depths = [], set()

    def visit(x, level):
        if isinstance(x, tuple):
            raise TypeError("block expects nested lists")
        if isinstance(x, list):
            if not x:
                raise ValueError("empty list in block")
            return [visit(v, level + 1) for v in x]
        depths.add(level)
        a = asarray(x)
        ranks.append(a.ndim)
        return a

    items = visit(arrays, 0)
    if len(depths) != 1:
        raise ValueError("list depths do not match")
    depth = depths.pop()
    rank = max(depth, max(ranks))

    def join(x, level):
        if not level:
            return x.reshape((1,) * (rank - x.ndim) + x.shape)
        return concatenate([join(v, level - 1) for v in x], axis=-level)

    return join(items, depth) if depth else items.copy()


def _axis(a, axis):
    a = asarray(a)
    return (a.ravel(), 0) if axis is None else (a, normalize_axis_index(axis, a.ndim))


def delete(arr, obj, axis=None):
    a, axis = _axis(arr, axis)
    n = a.shape[axis]
    keep = ndarray(n, bool)
    keep.fill(True)
    if not isinstance(obj, slice):
        idx = asarray(obj)
        if idx.dtype.kind == "b" and idx.shape != (n,):
            raise ValueError("boolean removal mask must match the axis")
    keep[obj] = False
    return take(a, keep.nonzero()[0], axis)


def insert(arr, obj, values, axis=None):
    a, axis = _axis(arr, axis)
    n = a.shape[axis]
    keys = arange(n)[obj] if isinstance(obj, slice) else asarray(obj)
    if keys.ndim > 1:
        raise ValueError("indices must be one-dimensional")
    if keys.dtype.kind == "b":
        if keys.shape != (n,):
            raise ValueError("boolean insertion mask must match the axis")
        keys = keys.nonzero()[0]
    positions = []
    for x in keys.flat:
        i = operator.index(x)
        if not -n <= i <= n:
            raise IndexError("insertion index out of bounds")
        positions.append(i + n if i < 0 else i)
    if not positions:
        return a.copy()
    data = array(values, dtype=a.dtype, copy=None, ndmin=a.ndim)
    if keys.ndim == 0:
        from ._manipulation import moveaxis

        data = moveaxis(data, 0, axis)
    if len(positions) == 1:
        positions *= data.shape[axis]
    # Equal positions retain insertion order, including unsorted requests.
    from ._sorting import _merge

    dest = [0] * len(positions)
    for rank, i in enumerate(_merge(positions)):
        dest[i] = positions[i] + rank
    shape = list(a.shape)
    shape[axis] += len(positions)
    result = ndarray(shape, a.dtype)
    mask = ndarray(shape[axis], bool)
    mask.fill(True)
    mask[dest] = False
    prefix = (slice(None),) * axis
    result[prefix + (dest,)] = data
    result[prefix + (mask,)] = a
    return result


def fromiter(iterable, dtype, count=-1, *, like=None):
    iterator = iter(iterable)
    count = operator.index(count)
    if count < 0:
        values = list(iterator)
        count = len(values)
        iterator = iter(values)
    result = ndarray(count, dtype)
    try:
        for i in range(count):
            result[i] = next(iterator)
    except StopIteration:
        raise ValueError("iterator too short") from None
    return result
