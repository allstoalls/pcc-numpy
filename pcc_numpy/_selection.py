"""Coordinate conversion, masked writes and indexed array operations.

Includes adaptations from NumPy 2.4.4. See licenses/NUMPY.txt.
Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
SPDX-License-Identifier: BSD-3-Clause
"""

from ._advanced import coordinates
from ._array import arange, asarray, ndarray, array, _cast_element
from ._axes import normalize_axis_index
from ._dtype import can_cast, result_type
from ._errors import report
from ._layout import (
    broadcast_shape,
    broadcast_strides,
    c_strides,
    compact_strides,
    elementwise_strides,
    normalize_shape,
    offsets,
    size_of,
)
from ._time import rescale
from ._ufunc import finish
from .exceptions import DTypePromotionError

_MISSING = object()


def _writable(a):
    if not isinstance(a, ndarray):
        raise TypeError("expected an array destination")
    if a._storage.readonly:
        raise ValueError("assignment destination is read-only")


def _positions(a, shape):
    steps = broadcast_strides(a.shape, a._strides, shape)
    return offsets(shape, steps, a._offset)


def _values(a):
    return (a._storage[i] for i in offsets(a.shape, a._strides, a._offset))


def _convert(x, source, destination):
    if source.kind in "mM" and destination.kind in "mM":
        return rescale(x, source.unit, destination.unit, source.kind == "M")
    return destination.convert(x, casting=True)


def broadcast_shapes(*args):
    result = ()
    for shape in args:
        result = broadcast_shape(result, normalize_shape(shape))
    return result


def broadcast_to(array, shape, subok=False):
    """Return a read-only view with zero strides on repeated dimensions."""
    a = array if subok and isinstance(array, ndarray) else asarray(array)
    shape = normalize_shape(shape)
    view = a._view(shape, broadcast_strides(a.shape, a._strides, shape), a._offset)
    view._storage = a._storage.toreadonly()
    return view


def broadcast_arrays(*args, subok=False):
    arrays = [array(x, copy=None, subok=True) if subok else asarray(x) for x in args]
    shape = broadcast_shapes(*(a.shape for a in arrays))
    result = []
    for a in arrays:
        if a.shape != shape:
            a = a._view(shape, broadcast_strides(a.shape, a._strides, shape), a._offset)
            a._warn_on_write = not a._storage.readonly
        result.append(a)
    return tuple(result)


def nonzero(a):
    a = asarray(a)
    if not a.ndim:
        raise ValueError(
            "Calling nonzero on 0d arrays is not allowed. Use np.atleast_1d(scalar).nonzero() instead."
        )
    if a.dtype.kind == "O":
        count = sum(bool(value) for value in _values(a))
        indices = coordinates(a)
        if indices[0].size != count:
            raise RuntimeError("number of non-zero elements changed during nonzero")
        return indices
    return coordinates(a.astype(bool) if a.dtype.kind == "T" else a)


# numpy/_core/numeric.py
def flatnonzero(a):
    return nonzero(asarray(a).ravel())[0]


def argwhere(a):
    from ._construction import asanyarray

    a = asanyarray(a)
    if not a.ndim:
        return argwhere(a.reshape(1))[:, :0]
    return asarray(a.nonzero(), int).T


# numpy/lib/_index_tricks_impl.py
def ix_(*args):
    """Build an open mesh for independent row and column selection."""
    out = []
    nd = len(args)
    for k, new in enumerate(args):
        if not isinstance(new, ndarray):
            new = asarray(new)
            if new.size == 0:
                new = new.astype(int)
        if new.ndim != 1:
            raise ValueError("Cross index must be 1 dimensional")
        if new.dtype.kind == "b":
            (new,) = new.nonzero()
        new = new.reshape((1,) * k + (new.size,) + (1,) * (nd - k - 1))
        out.append(new)
    return tuple(out)


def _common(values, arrays):
    sources = [
        v if type(v) in (bool, int, float, complex) else a
        for v, a in zip(values, arrays, strict=True)
    ]
    dt = result_type(*sources)
    if dt.kind in "SU" and any(type(v) in (int, float, complex) for v in values):
        raise DTypePromotionError("cannot combine a string array and a Python number")
    return dt


def _pick(index, choices, dt, shape, mask=None):
    result = ndarray(shape, dt)
    if mask is not None and result.size:
        layouts = [
            broadcast_strides(a.shape, a._strides, shape) for a in [mask, *choices]
        ]
        result._strides = elementwise_strides(shape, layouts)
    streams = [_positions(a, shape) for a in choices]
    for i, positions in zip(
        _positions(result, shape), zip(*streams, strict=True), strict=True
    ):
        k = next(index)
        a = choices[k]
        result._storage[i] = _convert(a._storage[positions[k]], a.dtype, dt)
    return result


def where(condition, x=_MISSING, y=_MISSING, /):
    if x is _MISSING and y is _MISSING:
        return nonzero(condition)
    if x is _MISSING or y is _MISSING:
        raise ValueError("either both or neither of x and y must be given")
    mask = asarray(condition)
    choices = [asarray(y), asarray(x)]
    dt = _common([y, x], choices)
    # Coerce weak Python scalars before applying the mask. Even a scalar
    # on the unselected branch can overflow a narrow floating-point dtype.
    if dt.kind in "fc":
        for i, v in enumerate((y, x)):
            if type(v) in (float, complex) and choices[i].dtype != dt:
                choices[i] = asarray(v, dt)
    shape = broadcast_shapes(mask.shape, *(a.shape for a in choices))
    return _pick(
        (int(bool(mask._storage[j])) for j in _positions(mask, shape)),
        choices,
        dt,
        shape,
        mask,
    )


def select(condlist, choicelist, default=0):
    """Choose the first true condition at each broadcast position."""
    if len(condlist) != len(choicelist):
        raise ValueError("condition and choice lists must have the same length")
    if not len(condlist):
        raise ValueError("select requires at least one condition")
    masks = [asarray(c) for c in condlist]
    if any(m.dtype.kind != "b" for m in masks):
        raise TypeError("conditions must be boolean")
    values = [*choicelist, default]
    choices = [asarray(v) for v in values]
    dt = _common(values, choices)
    shape = broadcast_shapes(*(a.shape for a in masks + choices))
    result = ndarray(shape, dt)
    result[...] = choices[-1]
    for mask, choice in reversed(list(zip(masks, choices[:-1], strict=True))):
        copyto(result, choice, where=mask, casting="unsafe")
    return result


def copyto(dst, src, casting="same_kind", where=True):
    _writable(dst)
    mask = asarray(where)
    if isinstance(where, ndarray) and mask.dtype.kind != "b":
        raise TypeError("where must be boolean")
    source = asarray(src)
    if dst.dtype.kind == "O" and type(src) in (bool, int, float, complex):
        source = asarray(src, dst.dtype)
    if (
        type(src) in (bool, int, float, complex)
        and dst.dtype.kind in "biufc"
        and casting not in ("no", "equiv")
    ):
        if (
            source.dtype.kind == dst.dtype.kind
            or type(src) is int
            and dst.dtype.kind in "iu"
        ):
            source = asarray(src, dst.dtype)
    if not can_cast(source, dst.dtype, casting):
        raise TypeError("cannot copy with the requested casting rule")
    while source.ndim > dst.ndim and source.shape[0] == 1:
        source = source.squeeze(0)
    if dst._storage.raw is source._storage.raw:
        source = source.copy()
    if dst._storage.raw is mask._storage.raw:
        mask = mask.copy()
    flags = set()
    for j, i, k in zip(
        _positions(dst, dst.shape),
        _positions(source, dst.shape),
        _positions(mask, dst.shape),
        strict=True,
    ):
        if mask._storage[k]:
            x = source._storage[i]
            dst._storage[j] = _cast_element(x, source.dtype, dst.dtype, flags)
    if flags:
        report(flags, "cast")


def _mode(mode):
    if mode not in ("raise", "wrap", "clip"):
        raise ValueError("expected mode raise, wrap or clip")
    return mode


def _bound(k, n, mode, negative=True):
    if n == 0:
        raise IndexError("cannot index an empty axis")
    if mode == "clip":
        return max(0, min(k, n - 1))
    if mode == "raise" and not (0 <= k < n or negative and -n <= k < 0):
        raise IndexError(f"index {k} is out of bounds for axis of size {n}")
    return k % n


def _indices(obj):
    if isinstance(obj, ndarray) and obj.dtype.kind not in "biu":
        raise TypeError("cannot safely cast indices to intp")
    return asarray(obj, int)


def take(a, indices, axis=None, out=None, mode="raise"):
    a = asarray(a)
    if axis is None or not a.ndim:
        a = a.ravel()
        axis = 0 if axis is None else axis
    axis = normalize_axis_index(axis, a.ndim)
    keys = _indices(indices)
    _mode(mode)
    if mode != "raise":
        keys = keys.copy()
        for i in range(keys.size):
            keys._storage[i] = _bound(keys._storage[i], a.shape[axis], mode)
    if out is not None:
        _writable(out)
        if not can_cast(out, a.dtype):
            raise TypeError("cannot safely cast output to source dtype")
    value = a[(slice(None),) * axis + (keys,)]
    result = asarray(value, a.dtype, order="C")
    return finish(result, out)


def _flat_position(a, k):
    pos = a._offset
    for n, step in zip(reversed(a.shape), reversed(a._strides), strict=True):
        k, i = divmod(k, n)
        pos += i * step
    return pos


def put(a, ind, v, mode="raise"):
    _writable(a)
    _mode(mode)
    values = list(_values(asarray(v, a.dtype)))
    if not values:
        return
    indices = list(_values(_indices(ind)))
    if not a.size and indices:
        raise IndexError("cannot replace elements of an empty array")
    for i, k in enumerate(indices):
        j = _bound(k, a.size, mode)
        a._storage[_flat_position(a, j)] = values[i % len(values)]


def _masked_write(a, mask, values, sequential):
    _writable(a)
    mask = asarray(mask)
    if mask.size != a.size:
        raise ValueError("mask and data must be the same size")
    if isinstance(values, ndarray) and not can_cast(values, a.dtype):
        raise TypeError("cannot cast values safely to the destination dtype")
    source = list(_values(asarray(values, a.dtype)))
    if mask._storage.raw is a._storage.raw:
        mask = mask.copy()
    count = 0
    for i, (dest, use) in enumerate(
        zip(_positions(a, a.shape), _values(mask), strict=True)
    ):
        if use:
            if not source:
                if sequential:
                    raise ValueError("Cannot insert from an empty array")
                return
            a._storage[dest] = source[(count if sequential else i) % len(source)]
            count += 1


def putmask(a, /, mask, values):
    """Cycle values by flat destination position."""
    _masked_write(a, mask, values, False)


# numpy/lib/_function_base_impl.py
def place(arr, mask, vals):
    """Cycle values by the number of true positions already written."""
    _masked_write(arr, mask, vals, True)


def extract(condition, arr):
    return take(asarray(arr).ravel(), flatnonzero(condition))


def compress(condition, a, axis=None, out=None):
    condition = asarray(condition)
    if condition.ndim != 1:
        raise ValueError("condition must be a one-dimensional array")
    return take(a, nonzero(condition)[0], axis=axis, out=out)


def choose(a, choices, out=None, mode="raise"):
    keys = _indices(a)
    choices = list(choices)
    if len(choices) + 1 > 64:
        raise ValueError("Need at least 0 and at most 64 array objects")
    arrays = [asarray(c) for c in choices]
    if not arrays:
        raise ValueError("no choices supplied")
    _mode(mode)
    shape = broadcast_shapes(keys.shape, *(x.shape for x in arrays))
    if len(shape) > 32:
        raise RuntimeError(f"iterator supports at most 32 dimensions but the array has {len(shape)}")
    if out is not None:
        _writable(out)

    def selected():
        for i in _positions(keys, shape):
            try:
                yield _bound(keys._storage[i], len(arrays), mode, False)
            except IndexError:
                raise ValueError("invalid entry in choice array") from None

    return finish(_pick(selected(), arrays, _common(choices, arrays), shape), out)


# numpy/lib/_shape_base_impl.py
def _make_along_axis_idx(arr_shape, indices, axis):
    if indices.dtype.kind not in "iu":
        raise IndexError("indices must be an integer array")
    if len(arr_shape) != indices.ndim:
        raise ValueError("indices and array must have the same number of dimensions")
    shape_ones = (1,) * indices.ndim
    dest_dims = list(range(axis)) + [None] + list(range(axis + 1, indices.ndim))
    fancy_index = []
    for dim, n in zip(dest_dims, arr_shape, strict=True):
        if dim is None:
            fancy_index.append(indices)
        else:
            ind_shape = shape_ones[:dim] + (-1,) + shape_ones[dim + 1 :]
            fancy_index.append(arange(n).reshape(ind_shape))
    return tuple(fancy_index)


def take_along_axis(arr, indices, axis=-1):
    from ._construction import asanyarray

    arr = asanyarray(arr)
    if axis is None:
        if indices.ndim != 1:
            raise ValueError("indices must be a single dimension when axis is None")
        arr = arr.ravel()
        axis = 0
    else:
        axis = normalize_axis_index(axis, arr.ndim)
    return arr[_make_along_axis_idx(arr.shape, indices, axis)]


def put_along_axis(arr, indices, values, axis):
    _writable(arr)
    if axis is None:
        if indices.ndim != 1:
            raise ValueError("indices must be a single dimension when axis is None")
        flat = arr.reshape(-1)
        flat[_make_along_axis_idx(flat.shape, indices, 0)] = values
        if flat._storage.raw is not arr._storage.raw:
            arr[...] = flat.reshape(arr.shape)
        return
    axis = normalize_axis_index(axis, arr.ndim)
    arr[_make_along_axis_idx(arr.shape, indices, axis)] = values


def _steps(shape, order):
    if order == "C":
        return c_strides(shape)
    if order == "F":
        return c_strides(shape[::-1])[::-1]
    raise ValueError("only C and F index orders are supported")


def ravel_multi_index(multi_index, dims, mode="raise", order="C"):
    from ._layout import check_size

    shape = normalize_shape(dims)
    check_size(shape, 1)
    if len(multi_index) != len(shape):
        raise ValueError("one coordinate array per dimension is required")
    modes = (mode,) * len(shape) if isinstance(mode, str) else tuple(mode)
    if len(modes) != len(shape):
        raise ValueError("expected one boundary mode per axis")
    if any(isinstance(k, (tuple, list)) and not k for k in multi_index):
        raise TypeError(
            "indices must be integral: the provided empty sequence was inferred as float"
        )
    arrays = [asarray(k) for k in multi_index]
    if any(a.dtype.kind not in "iu" for a in arrays):
        raise TypeError("only int indices permitted")
    result = ndarray(broadcast_shapes(*(a.shape for a in arrays)), int)
    for a, n, step, rule in zip(
        arrays, shape, _steps(shape, order), modes, strict=True
    ):
        _mode(rule)
        for i, p in enumerate(_positions(a, result.shape)):
            try:
                result._storage[i] += _bound(a._storage[p], n, rule, False) * step
            except IndexError:
                raise ValueError("invalid entry in coordinates array") from None
    return finish(result)


def unravel_index(indices, shape, order="C"):
    from ._layout import check_size

    shape = normalize_shape(shape)
    check_size(shape, 1)
    if isinstance(indices, (list, tuple)) and not indices:
        raise TypeError(
            "indices must be integral: the provided empty sequence was inferred as float"
        )
    indices = asarray(indices)
    if indices.dtype.kind not in "iu":
        raise TypeError("only int indices permitted")
    total = size_of(shape)
    steps = _steps(shape, order)
    storage = ndarray((indices.size, len(shape)), int)
    strides = compact_strides(indices.shape, indices._strides, len(shape))
    result = [storage._view(indices.shape, strides, axis) for axis in range(len(shape))]
    if not shape and indices.ndim:
        if any(k != 0 for k in _values(indices)):
            raise ValueError("index out of bounds")
        raise ValueError("multiple indices cannot index a 0d array")
    positions = offsets(indices.shape, strides, 0)
    for i, index in zip(positions, _values(indices), strict=True):
        if not 0 <= index < total:
            raise ValueError("index out of bounds")
        for out, step, n in zip(result, steps, shape, strict=True):
            out._storage[i + out._offset] = index // step % n
    return tuple(finish(a) for a in result)
