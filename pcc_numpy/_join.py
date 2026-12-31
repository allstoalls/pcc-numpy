"""Python implementation of the array join used by NumPy's stack helpers."""

from ._array import asarray, ndarray
from ._axes import normalize_axis_index
from ._dtype import can_cast, promote
from ._dtype import dtype as _dtype


def concatenate(arrays, axis=0, out=None, *, dtype=None, casting="same_kind"):
    values = [asarray(a) for a in arrays]
    if not values:
        raise ValueError("need at least one array to concatenate")
    if out is not None and dtype is not None:
        raise TypeError("cannot supply both out and dtype")
    if casting not in ("no", "equiv", "safe", "same_kind", "unsafe"):
        raise ValueError("invalid casting mode")
    if axis is None:
        values = [a.ravel() for a in values]
        axis = 0
    first = values[0]
    if first.ndim == 0:
        raise ValueError("zero-dimensional arrays cannot be concatenated")
    axis = normalize_axis_index(axis, first.ndim)
    shape = list(first.shape)
    shape[axis] = 0
    common = first.dtype
    for a in values:
        if a.ndim != first.ndim or any(
            n != first.shape[i] for i, n in enumerate(a.shape) if i != axis
        ):
            raise ValueError("array dimensions must match outside the join axis")
        shape[axis] += a.shape[axis]
        common = promote(common, a.dtype)
    if out is None:
        out = ndarray(shape, common if dtype is None else _dtype(dtype))
    elif out.shape != tuple(shape):
        raise ValueError("output array has the wrong shape")
    for a in values:
        if not can_cast(a.dtype, out.dtype, casting):
            raise TypeError("cannot cast input to the requested output dtype")
    # A later input can share memory with an earlier slice of the output.
    values = [a.copy() if a._data.raw is out._data.raw else a for a in values]
    start = 0
    for a in values:
        stop = start + a.shape[axis]
        out[(slice(None),) * axis + (slice(start, stop),)] = a
        start = stop
    return out
