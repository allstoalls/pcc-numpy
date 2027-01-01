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


def _range(s, *, grid=False):
    if not isinstance(s, slice):
        raise TypeError("grid indices must be slices")
    start = 0 if s.start is None else s.start
    step = 1 if s.step is None else s.step
    if isinstance(step, (complex, complexfloating)):
        count = int(abs(step))
        stride = (s.stop - start) / (count - 1) if count > 1 else 0.0
        dt = result_type(
            start,
            s.stop,
            step.dtype.component if isinstance(step, complexfloating) else float,
        )
        return arange(count, dtype=dt) * stride + start
    dt = result_type(start, s.stop, step)
    if not grid and dt.kind == "f" and dt.itemsize < 8:
        dt = float
    return arange(start, s.stop, step, dtype=dt)


class nd_grid:
    def __init__(self, sparse=False):
        self.sparse = sparse

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            return _range(key)
        vectors = [_range(s, grid=True) for s in key]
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
    r"""An instance which returns a dense multi-dimensional "meshgrid".

    An instance which returns a dense (or fleshed out) mesh-grid
    when indexed, so that each returned argument has the same shape.
    The dimensions and number of the output arrays are equal to the
    number of indexing dimensions.  If the step length is not a complex
    number, then the stop is not inclusive.

    However, if the step length is a **complex number** (e.g. 5j), then
    the integer part of its magnitude is interpreted as specifying the
    number of points to create between the start and stop values, where
    the stop value **is inclusive**.

    Returns
    -------
    mesh-grid : ndarray
        A single array, containing a set of `ndarray`\ s all of the same
        dimensions. stacked along the first axis.

    See Also
    --------
    ogrid : like `mgrid` but returns open (not fleshed out) mesh grids
    meshgrid: return coordinate matrices from coordinate vectors
    r_ : array concatenator
    :ref:`how-to-partition`

    Examples
    --------
    >>> import numpy as np
    >>> np.mgrid[0:5, 0:5]
    array([[[0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1],
            [2, 2, 2, 2, 2],
            [3, 3, 3, 3, 3],
            [4, 4, 4, 4, 4]],
           [[0, 1, 2, 3, 4],
            [0, 1, 2, 3, 4],
            [0, 1, 2, 3, 4],
            [0, 1, 2, 3, 4],
            [0, 1, 2, 3, 4]]])
    >>> np.mgrid[-1:1:5j]
    array([-1. , -0.5,  0. ,  0.5,  1. ])

    >>> np.mgrid[0:4].shape
    (4,)
    >>> np.mgrid[0:4, 0:5].shape
    (2, 4, 5)
    >>> np.mgrid[0:4, 0:5, 0:6].shape
    (3, 4, 5, 6)"""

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
        matrix_mode = None
        if len(key) == 1 and isinstance(key[0], str):
            import sys
            from ._classes import bmat

            frame = sys._getframe(1)
            return bmat(key[0], frame.f_locals, frame.f_globals)
        axis, ndmin, trans1d = self.axis, self.ndmin, self.trans1d
        objects, types = [], []
        for position, item in enumerate(key):
            if isinstance(item, str):
                if position != 0:
                    raise ValueError("directives must precede array entries")
                if item in ("r", "c"):
                    matrix_mode = item
                    continue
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
        dt = result_type(*types)
        if dt.kind in "iu":
            for item in types:
                if type(item) is int:
                    dt.convert(item)
        result = concatenate(objects, axis=axis, dtype=dt, casting="unsafe")
        if matrix_mode:
            from ._classes import asmatrix

            m = asmatrix(result)
            return m.T if matrix_mode == "c" and result.ndim == 1 else m
        return result


class RClass(AxisConcatenator):
    def __init__(self):
        super().__init__(0)


class CClass(AxisConcatenator):
    def __init__(self):
        super().__init__(-1, ndmin=2, trans1d=0)


r_ = RClass()
c_ = CClass()


def apply_along_axis(func1d, axis, arr, *args, **kwargs):
    from ._construction import asanyarray
    from .ma import MaskedArray
    from ._classes import matrix, asmatrix

    if isinstance(arr, matrix):
        return asmatrix(apply_along_axis(func1d, axis, arr.A, *args, **kwargs))
    arr = asanyarray(arr)
    axis = normalize_axis_index(axis, arr.ndim)
    view = moveaxis(arr, axis, -1)
    indices = ndindex(view.shape[:-1])
    try:
        first = next(indices)
    except StopIteration:
        raise ValueError("iteration dimensions cannot be empty") from None
    initial = func1d(view[first], *args, **kwargs)
    sample = asanyarray(initial)
    buffer = ndarray(view.shape[:-1] + sample.shape, sample.dtype)
    if isinstance(sample, MaskedArray):
        buffer = MaskedArray(buffer, copy=False)
    elif type(sample) is not ndarray:
        buffer = buffer.view(type(sample))
    buffer[first] = initial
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
