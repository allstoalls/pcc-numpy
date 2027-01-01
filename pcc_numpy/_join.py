"""Python implementation of the array join used by NumPy's stack helpers."""

from ._array import asarray, ndarray
from ._axes import normalize_axis_index
from ._dtype import can_cast, result_type, _chars
from ._dtype import dtype as _dtype


def concatenate(arrays, /, axis=0, out=None, *, dtype=None, casting="same_kind"):
    if hasattr(arrays, "__len__") and len(arrays) > 2147483647:
        raise ValueError(
            f"concatenate() only supports up to 2147483647 arrays but got {len(arrays)}."
        )
    if axis is not None:
        from operator import index

        axis = index(axis)
    arrays = tuple(arrays)
    values = [asarray(a) for a in arrays]
    if not values:
        raise ValueError("need at least one array to concatenate")
    if out is not None and dtype is not None:
        raise TypeError("cannot supply both out and dtype")
    if casting not in ("no", "equiv", "safe", "same_kind", "unsafe"):
        raise ValueError(
            "casting must be one of 'no', 'equiv', 'safe', 'same_kind' or 'unsafe'"
        )
    if axis is None:
        values = [a.ravel() for a in values]
        axis = 0
    first = values[0]
    if first.ndim == 0:
        raise ValueError("zero-dimensional arrays cannot be concatenated")
    axis = normalize_axis_index(axis, first.ndim)
    shape = list(first.shape)
    shape[axis] = 0
    common = result_type(
        *(
            x if type(x) in (int, bool, float, complex) else a
            for x, a in zip(arrays, values)
        )
    )
    for j, a in enumerate(values):
        if a.ndim != first.ndim:
            raise ValueError(
                "all the input arrays must have same number of dimensions, but "
                f"the array at index 0 has {first.ndim} dimension(s) and the array at index {j} has {a.ndim} dimension(s)"
            )
        for i, n in enumerate(a.shape):
            if i != axis and n != first.shape[i]:
                raise ValueError(
                    "all the input array dimensions except for the concatenation axis must match exactly, "
                    f"but along dimension {i}, the array at index 0 has size {first.shape[i]} and the array at index {j} has size {n}"
                )
        shape[axis] += a.shape[axis]
    if out is None:
        fortran = all(a.flags.f_contiguous for a in values) and not all(
            a.flags.c_contiguous for a in values
        )
        target = common if dtype is None else _dtype(dtype)
        if target.subdtype:
            raise TypeError("cannot concatenate into a subarray dtype")
        if target.kind in "SU" and not target.itemsize:
            width = max(_chars(a.dtype) for a in values)
            target = _dtype(target.kind + str(max(1, width)))
        out = ndarray(shape, target, order="F" if fortran else "C")
    elif out.shape != tuple(shape):
        raise ValueError("output array has the wrong shape")
    for a in values:
        if not can_cast(a.dtype, out.dtype, casting):
            raise TypeError("cannot cast input to the requested output dtype")
    # A later input can share memory with an earlier slice of the output.
    values = [a.copy() if a._storage.raw is out._storage.raw else a for a in values]
    start = 0
    for a in values:
        stop = start + a.shape[axis]
        out[(slice(None),) * axis + (slice(start, stop),)] = a
        start = stop
    return out
