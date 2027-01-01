# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
import sys
from ._array import asarray
from ._reductions import any
from ._math_extra import isreal

nx = nt = sys.modules[__package__]
__all__ = "sqrt log log2 logn log10 power arccos arcsin arctanh".split()


# numpy/lib/_scimath_impl.py
def _tocomplex(arr):
    """Convert its input `arr` to a complex array."""
    if issubclass(
        arr.dtype.type, (nt.single, nt.byte, nt.short, nt.ubyte, nt.ushort, nt.csingle)
    ):
        return arr.astype(nt.csingle)
    else:
        return arr.astype(nt.cdouble)


def _fix_real_lt_zero(x):
    """Convert `x` to complex if it has real, negative components."""
    x = asarray(x)
    if any(isreal(x) & (x < 0)):
        x = _tocomplex(x)
    return x


def _fix_int_lt_zero(x):
    """Convert `x` to double if it has real, negative components."""
    x = asarray(x)
    if any(isreal(x) & (x < 0)):
        x = x * 1.0
    return x


def _fix_real_abs_gt_1(x):
    """Convert `x` to complex if it has real components x_i with abs(x_i)>1."""
    x = asarray(x)
    if any(isreal(x) & (abs(x) > 1)):
        x = _tocomplex(x)
    return x


def sqrt(x):
    """Compute the square root of x."""
    x = _fix_real_lt_zero(x)
    return nx.sqrt(x)


def log(x):
    """Compute the natural logarithm of `x`."""
    x = _fix_real_lt_zero(x)
    return nx.log(x)


def log2(x):
    """Compute the logarithm base 2 of `x`."""
    x = _fix_real_lt_zero(x)
    return nx.log2(x)


def logn(n, x):
    """Take log base n of x."""
    x = _fix_real_lt_zero(x)
    n = _fix_real_lt_zero(n)
    return nx.log(x) / nx.log(n)


def log10(x):
    """Compute the logarithm base 10 of `x`."""
    x = _fix_real_lt_zero(x)
    return nx.log10(x)


def power(x, p):
    """Return x to the power p, (x**p)."""
    x = _fix_real_lt_zero(x)
    p = _fix_int_lt_zero(p)
    return nx.power(x, p)


def arccos(x):
    """Compute the inverse cosine of x."""
    x = _fix_real_abs_gt_1(x)
    return nx.arccos(x)


def arcsin(x):
    """Compute the inverse sine of x."""
    x = _fix_real_abs_gt_1(x)
    return nx.arcsin(x)


def arctanh(x):
    """Compute the inverse hyperbolic tangent of `x`."""
    x = _fix_real_abs_gt_1(x)
    return nx.arctanh(x)


# NumPy 2.4.4 array-function protocol exports.
from ._dispatch import install as _install_dispatch

_install_dispatch(
    globals(),
    ["arccos", "arcsin", "arctanh", "log", "log10", "log2", "logn", "power", "sqrt"],
)


def __dir__():
    return sorted(set(__all__) | {key for key in globals() if key.startswith("__")})
