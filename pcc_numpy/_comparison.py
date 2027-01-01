"""Comparisons adapted from NumPy 2.4.4, numpy/_core/numeric.py."""

# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import builtins
import sys
import warnings

np = sys.modules[__package__]

from ._array import asarray
from ._dtype import result_type
from ._errors import errstate
from ._ops import isfinite, isnan, less_equal
from ._reductions import all


def allclose(a, b, rtol=1.0e-5, atol=1.0e-8, equal_nan=False):
    """Test an entire broadcast comparison."""
    res = all(isclose(a, b, rtol=rtol, atol=atol, equal_nan=equal_nan))
    return builtins.bool(res)


def isclose(a, b, rtol=1.0e-5, atol=1.0e-8, equal_nan=False):

    # Turn all but python scalars into arrays.
    x, y, atol, rtol = (
        a if isinstance(a, (int, float, complex)) else np.asanyarray(a)
        for a in (a, b, atol, rtol)
    )

    if (
        type(x) is np.ndarray
        and type(y) is np.ndarray
        and x.ndim == 2
        and x.shape == y.shape
        and x.size
        and x.flags.c_contiguous
        and x.dtype.char == y.dtype.char == "d"
        and x._storage.typed is not None
        and y._storage.typed is not None
        and type(equal_nan) is bool
        and type(rtol) is type(atol) is float
        and 0 <= rtol <= 1
        and 0 <= atol <= 1
        and np.geterr()["under"] == "ignore"
    ):
        # Identical double matrices need no floating-point temporaries.
        # Compare numeric values, so signed zeros agree and NaNs still
        # go through the full comparison below.
        a_data, b_data = x._storage.typed, y._storage.typed
        rows, cols = x.shape
        dy, dx = y._strides
        if dy and builtins.all(
            a_data[x._offset + j :: cols][:rows]
            == b_data[y._offset + j * dx :: dy][:rows]
            for j in range(cols)
        ):
            return np.ones(x.shape, dtype=bool)

    # Make sure y is an inexact type to avoid bad behavior on abs(MIN_INT).
    # This will cause casting of x later. Also, make sure to allow subclasses
    # (e.g., for numpy.ma).
    # NOTE: We explicitly allow timedelta, which used to work. This could
    #       possibly be deprecated. See also gh-18286.
    #       timedelta works if `atol` is an integer or also a timedelta.
    #       Although, the default tolerances are unlikely to be useful
    if (dtype := getattr(y, "dtype", None)) is not None and dtype.kind != "m":
        dt = result_type(y, 1.0)
        y = np.asanyarray(y, dtype=dt)
    elif isinstance(y, int):
        y = float(y)

    # atol and rtol can be arrays
    if not (np.all(np.isfinite(atol)) and np.all(np.isfinite(rtol))):
        err_s = np.geterr()["invalid"]
        err_msg = f"One of rtol or atol is not valid, atol: {atol}, rtol: {rtol}"

        if err_s == "warn":
            warnings.warn(err_msg, RuntimeWarning, stacklevel=2)
        elif err_s == "raise":
            raise FloatingPointError(err_msg)
        elif err_s == "print":
            print(err_msg)

    with errstate(invalid="ignore"):
        result = less_equal(abs(x - y), atol + rtol * abs(y)) & isfinite(y) | (x == y)
        if equal_nan:
            result |= isnan(x) & isnan(y)

    return result[()]


def array_equal(a1, a2, equal_nan=False):
    """Require identical shapes and elementwise equality."""
    try:
        a1, a2 = asarray(a1), asarray(a2)
    except (ValueError, TypeError):
        return False
    if a1.shape != a2.shape:
        return False
    same = a1 == a2
    if equal_nan and a1.dtype.kind in "fcmMT" and a2.dtype.kind in "fcmMT":
        same = same | (isnan(a1) & isnan(a2))
    return builtins.bool(all(same))
