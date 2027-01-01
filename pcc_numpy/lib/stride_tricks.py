# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
import sys
import operator
from .._axes import normalize_axis_tuple
from .._layout import normalize_shape
from .._overlap import _bounds
from .._storage import Buffer

np = sys.modules[__package__.rpartition(".")[0]]
__all__ = ["as_strided", "sliding_window_view"]


class DummyArray:
    """Dummy object that just exists to hang __array_interface__ dictionaries
    and possibly keep alive a reference to a base array.
    """

    def __init__(self, interface, base=None):
        self.__array_interface__ = interface
        self.base = base


class _UnbackedView(Buffer):
    """Keep shape and stride metadata without exposing an invalid address."""

    unbacked = True

    def __init__(self, data, readonly):
        super().__init__(data.dtype, 0, data.raw, data.offset, data.pitch, readonly)
        self.typed = self.components = None

    def __getitem__(self, i):
        raise ValueError("view would exceed the array buffer")

    def __setitem__(self, i, value):
        raise ValueError("view would exceed the array buffer")

    def toreadonly(self):
        return type(self)(self, True)


def as_strided(x, shape=None, strides=None, subok=False, writeable=True):
    """Make a strided view. Out-of-bounds layouts support metadata queries only."""
    a = np.array(x, copy=None, subok=subok)
    shape = a.shape if shape is None else normalize_shape(shape)
    strides = (
        a.strides if strides is None else tuple(operator.index(s) for s in strides)
    )
    pitch = a._storage.pitch
    if len(shape) != len(strides):
        raise ValueError("stride vector and shape must have equal rank")
    if any(s % pitch for s in strides):
        if a.dtype.hasobject:
            raise ValueError("strides must align to the element grid")
        view = a._byte_view(a.dtype, shape, strides)
    else:
        view = a._view(shape, tuple(s // pitch for s in strides), a._offset)
    lo, hi = _bounds(view)
    limit = len(a._storage.raw) * (pitch if isinstance(a._storage.raw, list) else 1)
    if view.size and (lo < 0 or hi > limit):
        if view.dtype.hasobject:
            raise ValueError("view would exceed the array buffer")
        view._storage = _UnbackedView(view._storage, True)
    elif not writeable:
        view._storage = view._storage.toreadonly()
    return view


# numpy/lib/_stride_tricks_impl.py
def sliding_window_view(x, window_shape, axis=None, *, subok=False, writeable=False):
    """Create a sliding window view into the array with the given window shape."""
    window_shape = tuple(window_shape) if np.iterable(window_shape) else (window_shape,)
    x = np.array(x, copy=None, subok=subok)
    window_shape_array = np.array(window_shape)
    if np.any(window_shape_array < 0):
        raise ValueError("`window_shape` cannot contain negative values")
    if axis is None:
        axis = tuple(range(x.ndim))
        if len(window_shape) != len(axis):
            raise ValueError(
                f"Since axis is `None`, must provide window_shape for all dimensions of `x`; got {len(window_shape)} window_shape elements and `x.ndim` is {x.ndim}."
            )
    else:
        axis = normalize_axis_tuple(axis, x.ndim, allow_duplicate=True)
        if len(window_shape) != len(axis):
            raise ValueError(
                f"Must provide matching length window_shape and axis; got {len(window_shape)} window_shape elements and {len(axis)} axes elements."
            )
    out_strides = x.strides + tuple((x.strides[ax] for ax in axis))
    x_shape_trimmed = list(x.shape)
    for ax, dim in zip(axis, window_shape):
        if x_shape_trimmed[ax] < dim:
            raise ValueError("window shape cannot be larger than input array shape")
        x_shape_trimmed[ax] -= dim - 1
    out_shape = tuple(x_shape_trimmed) + window_shape
    return as_strided(
        x, strides=out_strides, shape=out_shape, subok=subok, writeable=writeable
    )


# NumPy 2.4.4 array-function protocol exports.
from .._dispatch import install as _install_dispatch

_install_dispatch(globals(), ["sliding_window_view"])


def __getattr__(name):
    if name in ("broadcast_arrays", "broadcast_to", "broadcast_shapes"):
        return getattr(np, name)
    raise AttributeError(name)


def _broadcast_shape(*args):

    # use the old-iterator because np.nditer does not handle size 0 arrays
    # consistently
    from .. import broadcast_to

    b = np.broadcast(*args[:64])
    # unfortunately, it cannot handle 64 or more arguments directly
    for pos in range(64, len(args), 63):
        # ironically, np.broadcast does not properly handle np.broadcast
        # objects (it treats them as scalars)
        # use broadcasting to avoid allocating the full array
        b = broadcast_to(0, b.shape)
        b = np.broadcast(b, *args[pos : (pos + 63)])
    return b.shape


def __dir__():
    return sorted(set(__all__) | {key for key in globals() if key.startswith("__")})
