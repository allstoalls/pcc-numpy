# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Array layout, sequence construction and concatenation."""

import functools
import itertools
import operator
import sys

from ._manipulation import ndim as _ndim, size as _size

_nx = sys.modules[__package__]

from ._array import array, asarray, arange, ndarray
from ._axes import normalize_axis_index
from ._layout import c_strides, compact_strides, normalize_shape
from ._join import concatenate
from ._products import _contiguous
from ._selection import take


class Flags:
    def __init__(self, a):
        self._a = a

    def __eq__(self, other):
        if not isinstance(other, Flags):
            return NotImplemented
        return all(
            getattr(self, attr) == getattr(other, attr)
            for attr in (
                "c_contiguous",
                "f_contiguous",
                "owndata",
                "writeable",
                "aligned",
            )
        )

    @property
    def c_contiguous(self):
        return _contiguous(self._a)

    @property
    def f_contiguous(self):
        return _contiguous(self._a, True)

    @property
    def owndata(self):
        return getattr(self._a, "_owns_empty_data", False) or (
            self._a.base is None and not getattr(self._a, "_external_data", False)
        )

    @property
    def _warn_on_write(self):
        return getattr(self._a, "_warn_on_write", False)

    @_warn_on_write.setter
    def _warn_on_write(self, value):
        self._a._warn_on_write = bool(value)

    @property
    def num(self):
        from ._core.multiarray import _flagdict

        return sum(_flagdict[key] for key in ("C", "F", "O", "A", "W", "X") if self[key])

    @property
    def behaved(self):
        return self.aligned and self.writeable

    @property
    def carray(self):
        return self.behaved and self.c_contiguous

    @property
    def farray(self):
        return self.behaved and self.fnc

    @property
    def aligned(self):
        if getattr(self._a, "_aligned", True) is False:
            return False
        alignment = self._a.dtype.alignment
        return not self._a._storage.offset % alignment and all(
            not s % alignment for s in self._a.strides
        )

    @property
    def writebackifcopy(self):
        return getattr(self._a, "_writebackifcopy", False)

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

    @property
    def fnc(self):
        return self.f_contiguous and not self.c_contiguous

    @property
    def forc(self):
        return self.f_contiguous or self.c_contiguous

    contiguous = c_contiguous
    fortran = f_contiguous

    def __getitem__(self, name):
        name = _flags.get(name.upper(), name.lower())
        if name not in (
            "c_contiguous",
            "f_contiguous",
            "fnc",
            "forc",
            "writebackifcopy",
            "behaved",
            "carray",
            "farray",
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
    X="writebackifcopy",
    B="behaved",
    CA="carray",
    FA="farray",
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
    if (
        result.dtype.kind == "b"
        and a.dtype.kind in "iuf"
        and a._storage.typed is not None
        and a._strides == result._strides
        and a.flags.forc
    ):
        values = a._storage.typed[a._offset : a._offset + a.size]
        result._storage.raw[:] = bytes(bool(v) for v in values)
    else:
        result[...] = a
    return result


def copy(a, order="K", subok=False):
    return array(a, copy=True, order=order, subok=subok)


def isfortran(a):
    return a.flags.f_contiguous and not a.flags.c_contiguous


def asanyarray(a, dtype=None, order=None, *, device=None, copy=None, like=None):
    if device not in (None, "cpu"):
        raise ValueError(f'Device not understood. Only "cpu" is allowed, but received: {device}')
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
    source = a
    a = asarray(a).ravel()
    result = ndarray(normalize_shape(new_shape), a.dtype)
    if a.size:
        for i in range(result.size):
            result._storage[i] = a._storage[a._offset + i % a.size * a._strides[0]]
    return source.__array_wrap__(result) if isinstance(source, ndarray) else result


# numpy/_core/shape_base.py
def _block_format_index(index):

    idx_str = "".join(f"[{i}]" for i in index if i is not None)
    return "arrays" + idx_str


def _block_check_depths_match(arrays, parent_index=[]):

    if isinstance(arrays, tuple):
        # not strictly necessary, but saves us from:
        #  - more than one way to do things - no point treating tuples like
        #    lists
        #  - horribly confusing behaviour that results when tuples are
        #    treated like ndarray
        raise TypeError(
            f"{_block_format_index(parent_index)} is a tuple. "
            "Only lists can be used to arrange blocks, and np.block does "
            "not allow implicit conversion from tuple to ndarray."
        )
    elif isinstance(arrays, list) and len(arrays) > 0:
        idxs_ndims = (
            _block_check_depths_match(arr, parent_index + [i])
            for i, arr in enumerate(arrays)
        )

        first_index, max_arr_ndim, final_size = next(idxs_ndims)
        for index, ndim, size in idxs_ndims:
            final_size += size
            if ndim > max_arr_ndim:
                max_arr_ndim = ndim
            if len(index) != len(first_index):
                raise ValueError(
                    "List depths are mismatched. First element was at "
                    f"depth {len(first_index)}, but there is an element at "
                    f"depth {len(index)} ({_block_format_index(index)})"
                )
            # propagate our flag that indicates an empty list at the bottom
            if index[-1] is None:
                first_index = index

        return first_index, max_arr_ndim, final_size
    elif isinstance(arrays, list) and len(arrays) == 0:
        # We've 'bottomed out' on an empty list
        return parent_index + [None], 0, 0
    else:
        # We've 'bottomed out' - arrays is either a scalar or an array
        size = _size(arrays)
        return parent_index, _ndim(arrays), size


def _atleast_nd(a, ndim):
    # Ensures `a` has at least `ndim` dimensions by prepending
    # ones to `a.shape` as necessary
    return array(a, ndmin=ndim, copy=None, subok=True)


def _accumulate(values):
    return list(itertools.accumulate(values))


def _concatenate_shapes(shapes, axis):

    # Cache a result that will be reused.
    shape_at_axis = [shape[axis] for shape in shapes]

    # Take a shape, any shape
    first_shape = shapes[0]
    first_shape_pre = first_shape[:axis]
    first_shape_post = first_shape[axis + 1 :]

    if any(
        shape[:axis] != first_shape_pre or shape[axis + 1 :] != first_shape_post
        for shape in shapes
    ):
        raise ValueError(f"Mismatched array shapes in block along axis {axis}.")

    shape = first_shape_pre + (sum(shape_at_axis),) + first_shape[axis + 1 :]

    offsets_at_axis = _accumulate(shape_at_axis)
    slice_prefixes = [
        (slice(start, end),)
        for start, end in zip([0] + offsets_at_axis, offsets_at_axis)
    ]
    return shape, slice_prefixes


def _block_info_recursion(arrays, max_depth, result_ndim, depth=0):

    if depth < max_depth:
        shapes, slices, arrays = zip(
            *[
                _block_info_recursion(arr, max_depth, result_ndim, depth + 1)
                for arr in arrays
            ]
        )

        axis = result_ndim - max_depth + depth
        shape, slice_prefixes = _concatenate_shapes(shapes, axis)

        # Prepend the slice prefix and flatten the slices
        slices = [
            slice_prefix + the_slice
            for slice_prefix, inner_slices in zip(slice_prefixes, slices)
            for the_slice in inner_slices
        ]

        # Flatten the array list
        arrays = functools.reduce(operator.add, arrays)

        return shape, slices, arrays
    else:
        # We've 'bottomed out' - arrays is either a scalar or an array
        # type(arrays) is not list
        # Return the slice and the array inside a list to be consistent with
        # the recursive case.
        arr = _atleast_nd(arrays, result_ndim)
        return arr.shape, [()], [arr]


def _block(arrays, max_depth, result_ndim, depth=0):

    if depth < max_depth:
        arrs = [_block(arr, max_depth, result_ndim, depth + 1) for arr in arrays]
        return concatenate(arrs, axis=-(max_depth - depth))
    else:
        # We've 'bottomed out' - arrays is either a scalar or an array
        # type(arrays) is not list
        return _atleast_nd(arrays, result_ndim)


def _block_dispatcher(arrays):
    # Use type(...) is list to match the behavior of np.block(), which special
    # cases list specifically rather than allowing for generic iterables or
    # tuple. Also, we know that list.__array_function__ will never exist.
    if isinstance(arrays, list):
        for subarrays in arrays:
            yield from _block_dispatcher(subarrays)
    else:
        yield arrays


def block(arrays):
    """Assemble an array from nested lists of blocks."""

    arrays, list_ndim, result_ndim, final_size = _block_setup(arrays)

    # It was found through benchmarking that making an array of final size
    # around 256x256 was faster by straight concatenation on a
    # i7-7700HQ processor and dual channel ram 2400MHz.
    # It didn't seem to matter heavily on the dtype used.
    #
    # A 2D array using repeated concatenation requires 2 copies of the array.
    #
    # The fastest algorithm will depend on the ratio of CPU power to memory
    # speed.
    # One can monitor the results of the benchmark
    # https://pv.github.io/numpy-bench/#bench_shape_base.Block2D.time_block2d
    # to tune this parameter until a C version of the `_block_info_recursion`
    # algorithm is implemented which would likely be faster than the python
    # version.
    if list_ndim * final_size > (2 * 512 * 512):
        return _block_slicing(arrays, list_ndim, result_ndim)
    else:
        return _block_concatenate(arrays, list_ndim, result_ndim)


def _block_setup(arrays):

    bottom_index, arr_ndim, final_size = _block_check_depths_match(arrays)
    list_ndim = len(bottom_index)
    if bottom_index and bottom_index[-1] is None:
        raise ValueError(f"List at {_block_format_index(bottom_index)} cannot be empty")
    result_ndim = max(arr_ndim, list_ndim)
    return arrays, list_ndim, result_ndim, final_size


def _block_slicing(arrays, list_ndim, result_ndim):
    shape, slices, arrays = _block_info_recursion(arrays, list_ndim, result_ndim)
    dtype = _nx.result_type(*[arr.dtype for arr in arrays])

    # Test preferring F only in the case that all input arrays are F
    F_order = all(arr.flags["F_CONTIGUOUS"] for arr in arrays)
    C_order = all(arr.flags["C_CONTIGUOUS"] for arr in arrays)
    order = "F" if F_order and not C_order else "C"
    result = _nx.empty(shape=shape, dtype=dtype, order=order)
    # Note: In a c implementation, the function
    # PyArray_CreateMultiSortedStridePerm could be used for more advanced
    # guessing of the desired order.

    for the_slice, arr in zip(slices, arrays):
        result[(Ellipsis,) + the_slice] = arr
    return result


def _block_concatenate(arrays, list_ndim, result_ndim):
    result = _block(arrays, list_ndim, result_ndim)
    if list_ndim == 0:
        # Catch an edge case where _block returns a view because
        # `arrays` is a single numpy array and not a list of numpy arrays.
        # This might copy scalars or lists twice, but this isn't a likely
        # usecase for those interested in performance
        result = result.copy()
    return result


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
        # A tuple here is a vector of positions, not a multi-axis key.
        obj = idx if idx.size or isinstance(obj, ndarray) else []
    keep[obj] = False
    result = take(a, keep.nonzero()[0], axis)
    if isfortran(a):
        result = asfortranarray(result)
    return arr.__array_wrap__(result) if isinstance(arr, ndarray) else result


def insert(arr, obj, values, axis=None):
    a, axis = _axis(arr, axis)
    n = a.shape[axis]
    keys = arange(n)[obj] if isinstance(obj, slice) else asarray(obj)
    if keys.ndim > 1:
        raise ValueError("indices must be one-dimensional")
    if keys.dtype.kind == "b":
        # NumPy 2.4.4 validates the original mask before taking its indices.
        if obj.ndim != 1:
            raise ValueError(
                "boolean array argument obj to insert must be one dimensional"
            )
        keys = keys.nonzero()[0]
    elif keys.dtype.kind not in "iu" and (keys.size or isinstance(obj, ndarray)):
        raise IndexError("arrays used as indices must be of integer (or boolean) type")
    positions = []
    for x in keys.flat:
        i = operator.index(x)
        if not -n <= i <= n:
            raise IndexError("insertion index out of bounds")
        positions.append(i + n if i < 0 else i)
    if not positions:
        result = a.copy()
        return arr.__array_wrap__(result) if isinstance(arr, ndarray) else result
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
    if isfortran(a):
        result = asfortranarray(result)
    return arr.__array_wrap__(result) if isinstance(arr, ndarray) else result


def fromiter(iterable, dtype, count=-1, *, like=None):
    dt = _nx.dtype(dtype)
    if dt.kind in "SUV" and dt.itemsize == 0 and dt.fields is None:
        raise ValueError("Must specify length when using variable-size data-type")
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
        raise ValueError(
            f"iterator too short: Expected {count} but iterator had only {i} items."
        ) from None
    return result
