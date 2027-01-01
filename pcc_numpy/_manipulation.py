# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause


from ._array import asarray
from ._axes import normalize_axis_index, normalize_axis_tuple
from ._indexing import s_
from ._layout import size_of
from .exceptions import AxisError


def _wrapit(obj, method, *args, **kwds):
    """Use our array constructor for inputs without a matching array method."""
    return getattr(asarray(obj), method)(*args, **kwds)


# numpy/_core/fromnumeric.py
def _wrapfunc(obj, method, *args, **kwds):
    bound = getattr(obj, method, None)
    if bound is None:
        return _wrapit(obj, method, *args, **kwds)

    try:
        return bound(*args, **kwds)
    except TypeError:
        # A TypeError occurs if the object does have such a method in its
        # class, but its signature is not identical to that of NumPy's. This
        # situation has occurred in the case of a downstream library like
        # 'pandas'.
        #
        # Call _wrapit from within the except clause to ensure a potential
        # exception has a traceback chain.
        return _wrapit(obj, method, *args, **kwds)


def ravel(a, order="C"):
    """Return a contiguous one-dimensional array."""
    return asarray(a).ravel(order=order)


def shape(a):
    """Return the shape of an array."""
    try:
        result = a.shape
    except AttributeError:
        result = asarray(a).shape
    return result


def ndim(a):
    """Return the number of dimensions of an array."""
    try:
        return a.ndim
    except AttributeError:
        return asarray(a).ndim


def size(a, axis=None):
    """Return the number of elements along a given axis."""
    if axis is None:
        try:
            return a.size
        except AttributeError:
            return asarray(a).size
    else:
        _shape = shape(a)

        axis = normalize_axis_tuple(axis, len(_shape), allow_duplicate=False)
        return size_of(_shape[ax] for ax in axis)


def reshape(a, /, shape, order="C", *, copy=None):
    """Gives a new shape to an array without changing its data."""
    if copy is not None:
        return _wrapfunc(a, "reshape", shape, order=order, copy=copy)
    return _wrapfunc(a, "reshape", shape, order=order)


def squeeze(a, axis=None):
    """Remove axes of length one from `a`."""
    try:
        squeeze = a.squeeze
    except AttributeError:
        return _wrapit(a, "squeeze", axis=axis)
    if axis is None:
        return squeeze()
    else:
        return squeeze(axis=axis)


def transpose(a, axes=None):
    """Returns an array with axes transposed."""
    return _wrapfunc(a, "transpose", axes)


def swapaxes(a, axis1, axis2):
    """Interchange two axes of an array."""
    return _wrapfunc(a, "swapaxes", axis1, axis2)


def matrix_transpose(x, /):
    """Transposes a matrix (or a stack of matrices) ``x``."""
    x = asarray(x)
    if x.ndim < 2:
        raise ValueError(
            f"Input array must be at least 2-dimensional, but it is {x.ndim}"
        )
    return swapaxes(x, -1, -2)


# numpy/_core/numeric.py
def rollaxis(a, axis, start=0):
    """Roll the specified axis backwards, until it lies in a given position."""
    n = a.ndim
    axis = normalize_axis_index(axis, n)
    if start < 0:
        start += n
    msg = "'%s' arg requires %d <= %s < %d, but %d was passed in"
    if not (0 <= start < n + 1):
        raise AxisError(msg % ("start", -n, "start", n + 1, start))
    if axis < start:
        # it's been removed
        start -= 1
    if axis == start:
        return a[...]
    axes = list(range(n))
    axes.remove(axis)
    axes.insert(start, axis)
    return a.transpose(axes)


def moveaxis(a, source, destination):
    """Move axes of an array to new positions."""
    try:
        # allow duck-array types if they define transpose
        transpose = a.transpose
    except AttributeError:
        a = asarray(a)
        transpose = a.transpose

    source = normalize_axis_tuple(source, a.ndim, "source")
    destination = normalize_axis_tuple(destination, a.ndim, "destination")
    if len(source) != len(destination):
        raise ValueError(
            "`source` and `destination` arguments must have the same number of elements"
        )

    order = [n for n in range(a.ndim) if n not in source]

    for dest, src in sorted(zip(destination, source)):
        order.insert(dest, src)

    result = transpose(order)
    return result


# numpy/_core/shape_base.py
def unstack(x, /, *, axis=0):
    """Split an array into a sequence of arrays along the given axis."""
    if x.ndim == 0:
        raise ValueError("Input array must be at least 1-d.")
    return tuple(moveaxis(x, axis, 0))


# numpy/lib/_shape_base_impl.py
def expand_dims(a, axis):
    """Expand the shape of an array."""
    from ._construction import asanyarray
    from ._classes import matrix

    a = asarray(a) if isinstance(a, matrix) else asanyarray(a)

    if not isinstance(axis, (tuple, list)):
        axis = (axis,)

    out_ndim = len(axis) + a.ndim
    axis = normalize_axis_tuple(axis, out_ndim)

    shape_it = iter(a.shape)
    shape = [1 if ax in axis else next(shape_it) for ax in range(out_ndim)]

    return a.reshape(shape)


def array_split(ary, indices_or_sections, axis=0):
    """Split an array into multiple sub-arrays."""
    try:
        Ntotal = ary.shape[axis]
    except AttributeError:
        Ntotal = len(ary)
    try:
        # handle array case.
        Nsections = len(indices_or_sections) + 1
        div_points = [0] + list(indices_or_sections) + [Ntotal]
    except TypeError:
        # indices_or_sections is a scalar, not an array.
        Nsections = int(indices_or_sections)
        if Nsections <= 0:
            raise ValueError("number sections must be larger than 0.") from None
        Neach_section, extras = divmod(Ntotal, Nsections)
        section_sizes = (
            [0] + extras * [Neach_section + 1] + (Nsections - extras) * [Neach_section]
        )
        div_points = [0]
        for length in section_sizes[1:]:
            div_points.append(div_points[-1] + length)

    sub_arys = []
    sary = swapaxes(ary, axis, 0)
    for i in range(Nsections):
        st = div_points[i]
        end = div_points[i + 1]
        sub_arys.append(swapaxes(sary[st:end], axis, 0))

    return sub_arys


def split(ary, indices_or_sections, axis=0):
    """Split an array into multiple sub-arrays as views into `ary`."""
    try:
        len(indices_or_sections)
    except TypeError:
        sections = indices_or_sections
        N = ary.shape[axis]
        if N % sections:
            raise ValueError(
                "array split does not result in an equal division"
            ) from None
    return array_split(ary, indices_or_sections, axis)


def hsplit(ary, indices_or_sections):
    """Split an array into multiple sub-arrays horizontally (column-wise)."""
    if ndim(ary) == 0:
        raise ValueError("hsplit only works on arrays of 1 or more dimensions")
    if ary.ndim > 1:
        return split(ary, indices_or_sections, 1)
    else:
        return split(ary, indices_or_sections, 0)


def vsplit(ary, indices_or_sections):
    """Split an array into multiple sub-arrays vertically (row-wise)."""
    if ndim(ary) < 2:
        raise ValueError("vsplit only works on arrays of 2 or more dimensions")
    return split(ary, indices_or_sections, 0)


def dsplit(ary, indices_or_sections):
    """Split array into multiple sub-arrays along the 3rd axis (depth)."""
    if ndim(ary) < 3:
        raise ValueError("dsplit only works on arrays of 3 or more dimensions")
    return split(ary, indices_or_sections, 2)


# numpy/lib/_function_base_impl.py
def flip(m, axis=None):
    """Reverse the order of elements in an array along the given axis."""
    if not hasattr(m, "ndim"):
        m = asarray(m)
    if axis is None:
        indexer = (s_[::-1],) * m.ndim
    else:
        axis = normalize_axis_tuple(axis, m.ndim)
        indexer = [s_[:]] * m.ndim
        for ax in axis:
            indexer[ax] = s_[::-1]
        indexer = tuple(indexer)
    return m[indexer]


def rot90(m, k=1, axes=(0, 1)):
    """Rotate an array by 90 degrees in the plane specified by axes."""
    axes = tuple(axes)
    if len(axes) != 2:
        raise ValueError("len(axes) must be 2.")

    m = asarray(m)

    if axes[0] == axes[1] or abs(axes[0] - axes[1]) == m.ndim:
        raise ValueError("Axes must be different.")

    if axes[0] >= m.ndim or axes[0] < -m.ndim or axes[1] >= m.ndim or axes[1] < -m.ndim:
        raise ValueError(f"Axes={axes} out of range for array of ndim={m.ndim}.")

    k %= 4

    if k == 0:
        return m[:]
    if k == 2:
        return flip(flip(m, axes[0]), axes[1])

    axes_list = list(range(m.ndim))
    (axes_list[axes[0]], axes_list[axes[1]]) = (axes_list[axes[1]], axes_list[axes[0]])

    if k == 1:
        return transpose(flip(m, axes[1]), axes_list)
    else:
        # k == 3
        return flip(transpose(m, axes_list), axes[1])


# numpy/lib/_type_check_impl.py
def real(val):
    """Return the real part of the complex argument."""
    try:
        return val.real
    except AttributeError:
        return asarray(val).real


def imag(val):
    """Return the imaginary part of the complex argument."""
    try:
        return val.imag
    except AttributeError:
        return asarray(val).imag
