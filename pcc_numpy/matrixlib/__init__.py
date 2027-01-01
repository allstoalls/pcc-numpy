"""Sub-package containing the matrix class and related functions.

"""
from . import defmatrix
from .defmatrix import *

__all__ = defmatrix.__all__

def test(*args, **kwargs):
    from .. import test as run
    return run(*args, **kwargs)
