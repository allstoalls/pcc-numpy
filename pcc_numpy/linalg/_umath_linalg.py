"""Stacked determinant loops with optional retained core dimensions."""

from . import det as _det, slogdet as _slogdet
from .._array import asarray


def _retain(value):
    a = asarray(value)
    return a.reshape(a.shape + (1, 1))


def det(a, *, keepdims=False):
    result = _det(a)
    return _retain(result) if keepdims else result


def slogdet(a, *, keepdims=False):
    result = _slogdet(a)
    return tuple(map(_retain, result)) if keepdims else result


def _reject_indexed_update(*args):
    raise TypeError("at is not supported for generalized ufuncs")


det.at = slogdet.at = _reject_indexed_update
