"""Masked arrays, reductions and structured records."""

from . import core, extras
from . import mrecords as mrecords

__all__ = ["core", "extras", *core.__all__, *extras.__all__]
for _module in (core, extras):
    globals().update({name: getattr(_module, name) for name in _module.__all__})
