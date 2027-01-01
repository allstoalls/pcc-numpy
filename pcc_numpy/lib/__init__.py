"""Array utilities and file access."""

from . import array_utils, mixins

__all__ = [
    "Arrayterator",
    "NumpyVersion",
    "array_utils",
    "format",
    "mixins",
    "npyio",
    "scimath",
]


def __getattr__(name):
    if name == "math":
        import math, warnings

        warnings.warn(
            "np.lib.math is deprecated. Import math directly.",
            DeprecationWarning,
            stacklevel=2,
        )
        return math
    if name == "_nanfunctions_impl":
        from importlib import import_module

        return import_module("._nanfunctions_impl", __name__)
    if name in ("_index_tricks_impl", "_shape_base_impl"):
        from .. import _index_helpers

        return _index_helpers
    if name == "scimath":
        from .. import emath

        return emath
    if name == "Arrayterator":
        from ._arrayterator_impl import Arrayterator

        return Arrayterator
    if name == "NumpyVersion":
        from ._version import NumpyVersion

        return NumpyVersion
    if name in ("format", "npyio", "introspect", "stride_tricks", "recfunctions"):
        from importlib import import_module

        return import_module(f".{name}", __name__)
    raise AttributeError(name)


tracemalloc_domain = 0


def add_docstring(obj, doc):
    if obj.__doc__ == doc:
        return
    if obj.__doc__ is not None:
        raise RuntimeError("object already has a docstring")
    obj.__doc__ = doc


def add_newdoc(place, obj, doc, warn_on_python=True):
    from importlib import import_module

    if place == "numpy" or place.startswith("numpy."):
        place = __package__.partition(".")[0] + place[5:]
    target = getattr(import_module(place), obj)
    for entry in doc if isinstance(doc, list) else [doc]:
        dest, text = (
            (getattr(target, entry[0]), entry[1])
            if isinstance(entry, tuple)
            else (target, entry)
        )
        if dest.__doc__ is None:
            add_docstring(dest, text.strip())


__all__ += (
    "add_docstring add_newdoc introspect stride_tricks tracemalloc_domain".split()
)


def __dir__():
    return sorted(set(__all__) | {key for key in globals() if key.startswith("__")})
