# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# SPDX-License-Identifier: BSD-3-Clause

"""Axis validation."""

from .._axes import normalize_axis_index, normalize_axis_tuple

__all__ = ["normalize_axis_index", "normalize_axis_tuple"]


def byte_bounds(a):
    from .._array import asarray
    from .._overlap import _bounds

    a = asarray(a)
    low, high = _bounds(a)
    start = a.ctypes.data - a._storage.offset - a._offset * a._storage.pitch
    return (start + low, start + high) if a.size else (0, 0)


__all__.append("byte_bounds")


normalize_axis_index.__module__ = normalize_axis_tuple.__module__ = __name__
