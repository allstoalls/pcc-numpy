"""Helpers for reading the legacy numpy.core namespace."""

from .. import char as defchararray
from .. import _shape as shape_base
from .._core import multiarray, numerictypes
from .. import _functions as function_base
from .. import _manipulation as fromnumeric
from .._core import umath, arrayprint
from .._core import _internal, einsumfunc, records
from .. import _dtype as getlimits
from .._core import numeric, printoptions as printoptions
from importlib import import_module as _import_module

lib = _import_module(".._core.lib", __name__)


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


# Importing the old path must return the module used by the new path.
import sys as _sys

for _name in [*__all__, "printoptions", "lib"]:
    _sys.modules.setdefault(f"{__name__}.{_name}", globals()[_name])


def __dir__():
    return sorted(key for key in globals() if key.startswith("__"))
