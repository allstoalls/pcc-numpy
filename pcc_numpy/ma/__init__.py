"""Exceptions and sequence helpers used by masked arrays."""

from . import core, extras
from .core import MAError, MaskError

__all__ = ["MAError", "MaskError", "core", "extras"]
