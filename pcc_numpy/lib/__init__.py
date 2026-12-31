"""Array utilities and file access."""

from . import array_utils, mixins

__all__ = ["Arrayterator", "NumpyVersion", "array_utils", "format", "mixins", "npyio"]


def __getattr__(name):
    if name == "Arrayterator":
        from ._arrayterator_impl import Arrayterator

        return Arrayterator
    if name == "NumpyVersion":
        from ._version import NumpyVersion

        return NumpyVersion
    if name in ("format", "npyio"):
        from importlib import import_module

        return import_module(f".{name}", __name__)
    raise AttributeError(name)
