"""Structured arithmetic in Python with explicit loop registration."""

from .. import asarray, broadcast_shapes, dtype, empty, add
from .._ufunc import ufunc

_loops = {}


def _register(dt, loop):
    if dt in _loops:
        raise RuntimeError("loop already registered for this descriptor")
    _loops[dt] = loop


def _triplet(a, b, out):
    for name in a.dtype.names:
        add(a[name], b[name], out=out[name])


_triplet_dtype = dtype("u8,u8,u8")
_register(_triplet_dtype, _triplet)


class _AddTriplet(ufunc):
    def __call__(self, a, b, out=None):
        a, b = asarray(a), asarray(b)
        if a.dtype != b.dtype or a.dtype not in _loops:
            raise TypeError("expected matching unsigned integer triplets")
        if out is None:
            out = empty(broadcast_shapes(a.shape, b.shape), dtype=a.dtype)
        _loops[a.dtype](a, b, out)
        return out


add_triplet = _AddTriplet("add_triplet", 2)
add_triplet.__module__ = __name__


def register_fail():
    _register(_triplet_dtype, _triplet)
