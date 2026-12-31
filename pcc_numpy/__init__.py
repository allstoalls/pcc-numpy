"""Pure Python arrays for PCC."""

from . import exceptions, fft, linalg, ma, polynomial, rec
from ._array import arange, array, asarray, flatiter, ndarray, ones, zeros
from ._core.einsumfunc import einsum_path
from ._dtype import dtype, float64, int64
from ._grid import diag_indices_from, eye, fromfunction, identity, indices, outer
from ._indexing import diag_indices, index_exp, ndenumerate, ndindex, s_
from ._join import concatenate
from ._manipulation import (
    array_split,
    dsplit,
    expand_dims,
    flip,
    hsplit,
    imag,
    matrix_transpose,
    moveaxis,
    ndim,
    ravel,
    real,
    reshape,
    rollaxis,
    rot90,
    shape,
    size,
    split,
    squeeze,
    swapaxes,
    transpose,
    unstack,
    vsplit,
)
from ._numbers import base_repr, binary_repr, iterable
from ._ops import add, matmul, multiply
from ._shape import atleast_1d, atleast_2d, atleast_3d, fliplr, flipud, newaxis
from ._stack import column_stack, dstack, hstack, stack, vstack


def __getattr__(name):
    # File IO, version parsing and typing have no role in an array calculation.
    if name in ("lib", "typing"):
        from importlib import import_module

        return import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "add",
    "arange",
    "array",
    "array_split",
    "asarray",
    "atleast_1d",
    "atleast_2d",
    "atleast_3d",
    "base_repr",
    "binary_repr",
    "column_stack",
    "concatenate",
    "diag_indices",
    "diag_indices_from",
    "dsplit",
    "dstack",
    "dtype",
    "einsum_path",
    "exceptions",
    "expand_dims",
    "eye",
    "fft",
    "flatiter",
    "flip",
    "fliplr",
    "flipud",
    "float64",
    "fromfunction",
    "hsplit",
    "hstack",
    "identity",
    "imag",
    "index_exp",
    "indices",
    "int64",
    "iterable",
    "lib",
    "linalg",
    "ma",
    "matmul",
    "matrix_transpose",
    "moveaxis",
    "multiply",
    "ndarray",
    "ndenumerate",
    "ndim",
    "ndindex",
    "newaxis",
    "ones",
    "outer",
    "polynomial",
    "ravel",
    "real",
    "rec",
    "reshape",
    "rollaxis",
    "rot90",
    "s_",
    "shape",
    "size",
    "split",
    "squeeze",
    "stack",
    "swapaxes",
    "transpose",
    "typing",
    "unstack",
    "vsplit",
    "vstack",
    "zeros",
]
