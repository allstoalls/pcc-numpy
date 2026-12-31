"""Pure Python arrays for PCC."""

from ._array import arange, array, asarray, ndarray, ones, zeros
from ._dtype import dtype, float64, int64
from ._ops import add, matmul, multiply
from ._shape import atleast_1d, atleast_2d, atleast_3d, fliplr, flipud, newaxis

__all__ = [
    "add",
    "arange",
    "array",
    "asarray",
    "atleast_1d",
    "atleast_2d",
    "atleast_3d",
    "dtype",
    "fliplr",
    "flipud",
    "float64",
    "int64",
    "matmul",
    "multiply",
    "ndarray",
    "newaxis",
    "ones",
    "zeros",
]
