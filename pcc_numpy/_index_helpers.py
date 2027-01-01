"""Index grids and functions applied to slices.

Adapted from NumPy 2.4.4, numpy/lib/_index_tricks_impl.py and
numpy/lib/_shape_base_impl.py. See licenses/NUMPY.txt.
Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
SPDX-License-Identifier: BSD-3-Clause
"""

from ._array import arange, array, asarray, ndarray
from ._axes import normalize_axis_index
from ._dtype import result_type
from ._indexing import ndindex
from ._join import concatenate
from ._manipulation import expand_dims, moveaxis
from ._scalars import complexfloating


def _range(s):
    if not isinstance(s, slice):
        raise TypeError("grid indices must be slices")
    start = 0 if s.start is None else s.start
    step = 1 if s.step is None else s.step
    if isinstance(step, (complex, complexfloating)):
        count = int(abs(step))
        stride = (s.stop - start) / (count - 1) if count > 1 else 0.0
        return arange(count, dtype=float) * stride + start
    return arange(start, s.stop, step)


class nd_grid:
    def __init__(self, sparse=False):
        self.sparse = sparse

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            return _range(key)
        vectors = [_range(s) for s in key]
        dt = result_type(*vectors)
        shape = tuple(v.size for v in vectors)
        open_grid = tuple(
            v.astype(dt, copy=False)[
                (None,) * axis + (slice(None),) + (None,) * (len(key) - axis - 1)
            ]
            for axis, v in enumerate(vectors)
        )
        if self.sparse:
            return open_grid
        grid = ndarray((len(key),) + shape, dt)
        for i, values in enumerate(open_grid):
            grid[i] = values
        return grid


class MGridClass(nd_grid):
    def __init__(self):
        super().__init__(False)


class OGridClass(nd_grid):
    def __init__(self):
        super().__init__(True)


mgrid = MGridClass()
ogrid = OGridClass()


class AxisConcatenator:
    def __init__(self, axis=0, ndmin=1, trans1d=-1):
        self.axis = axis
        self.ndmin = ndmin
        self.trans1d = trans1d

    def __len__(self):
        return 0

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            key = (key,)
        axis, ndmin, trans1d = self.axis, self.ndmin, self.trans1d
        objects, types = [], []
        for position, item in enumerate(key):
            if isinstance(item, str):
                if position != 0:
                    raise ValueError("directives must precede array entries")
                if item in ("r", "c"):
                    raise NotImplementedError("matrix-class output is unavailable")
                parts = item.split(",")
                if len(parts) > 3:
                    raise ValueError("unknown concatenation directive")
                axis = int(parts[0])
                if len(parts) > 1:
                    ndmin = int(parts[1])
                if len(parts) > 2:
                    trans1d = int(parts[2])
                continue
            obj = _range(item) if isinstance(item, slice) else asarray(item)
            types.append(
                item if type(item) in (int, float, complex, bool) else obj.dtype
            )
            extra = ndmin - obj.ndim
            if extra > 0:
                obj = array(obj, copy=None, ndmin=ndmin)
                if trans1d != -1:
                    first = trans1d if trans1d >= 0 else trans1d + extra + 1
                    axes = list(range(ndmin))
                    obj = obj.transpose(axes[:first] + axes[extra:] + axes[first:extra])
            objects.append(obj)
        if not objects:
            raise ValueError("at least one entry is required")
        return concatenate(
            objects, axis=axis, dtype=result_type(*types), casting="unsafe"
        )


class RClass(AxisConcatenator):
    def __init__(self):
        super().__init__(0)


class CClass(AxisConcatenator):
    def __init__(self):
        super().__init__(-1, ndmin=2, trans1d=0)


r_ = RClass()
c_ = CClass()


def apply_along_axis(func1d, axis, arr, *args, **kwargs):
    arr = asarray(arr)
    axis = normalize_axis_index(axis, arr.ndim)
    view = moveaxis(arr, axis, -1)
    indices = ndindex(view.shape[:-1])
    try:
        first = next(indices)
    except StopIteration:
        raise ValueError("iteration dimensions cannot be empty") from None
    sample = asarray(func1d(view[first], *args, **kwargs))
    buffer = ndarray(view.shape[:-1] + sample.shape, sample.dtype)
    buffer[first] = sample
    for index in indices:
        buffer[index] = func1d(view[index], *args, **kwargs)
    axes = tuple(range(buffer.ndim))
    tail = arr.ndim - 1
    return buffer.transpose(axes[:axis] + axes[tail:] + axes[axis:tail])


def apply_over_axes(func, a, axes):
    val = asarray(a)
    if asarray(axes).ndim == 0:
        axes = (axes,)
    for axis in axes:
        axis = normalize_axis_index(axis, val.ndim)
        res = asarray(func(val, axis))
        if res.ndim == val.ndim - 1:
            res = expand_dims(res, axis)
        if res.ndim != val.ndim:
            raise ValueError("function returned an array of incorrect rank")
        val = res
    return val
