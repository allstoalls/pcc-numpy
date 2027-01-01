"""Helpers for reading the legacy numpy.core namespace."""

from .. import char as defchararray
from .. import _shape as shape_base
from .. import _array as multiarray
from .. import _dtype as numerictypes
from .. import _functions as function_base
from .. import _manipulation as fromnumeric
from .. import _ops as umath
from .. import _printing as arrayprint
from .._core import _internal, einsumfunc, records
from .. import _dtype as getlimits
from .. import _array as numeric


__all__ = [
    "_internal",
    "arrayprint",
    "defchararray",
    "einsumfunc",
    "fromnumeric",
    "function_base",
    "getlimits",
    "multiarray",
    "numeric",
    "numerictypes",
    "records",
    "shape_base",
    "umath",
]


def __getattr__(name):
    from importlib import import_module

    if name.startswith("__"):
        raise AttributeError(name)
    return getattr(import_module("..", __name__), name)


from .. import ctypeslib as _dtype_ctypes
from .. import _ops as _multiarray_umath
from . import overrides as overrides

__all__ += ["_dtype_ctypes", "_multiarray_umath", "overrides"]
