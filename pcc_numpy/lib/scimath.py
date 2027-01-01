"""Public import path for complex-valued elementary functions."""

from .. import emath

__all__ = emath.__all__
globals().update({name: getattr(emath, name) for name in __all__})

import sys

sys.modules[__name__] = emath
