"""Comparisons adapted from NumPy 2.4.4, numpy/_core/numeric.py."""

# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import builtins

from ._array import asarray
from ._dtype import result_type
from ._errors import errstate, report
from ._ops import absolute, equal, isfinite, isnan, less_equal, multiply, subtract
from ._reductions import all


def allclose(a, b, rtol=1.0e-5, atol=1.0e-8, equal_nan=False):
    """Test an entire broadcast comparison."""
    res = all(isclose(a, b, rtol=rtol, atol=atol, equal_nan=equal_nan))
    return builtins.bool(res)


def isclose(a, b, rtol=1.0e-5, atol=1.0e-8, equal_nan=False):
    """Compare absolute error against a tolerance relative to the second input."""
    x, y = asarray(a), asarray(b)
    if y.dtype.kind != "m":
        y = asarray(y, dtype=result_type(y, 1.0))
    if not (all(isfinite(atol)) and all(isfinite(rtol))):
        report({"invalid"}, "isclose tolerance")
    with errstate(invalid="ignore"):
        limit = asarray(atol) + multiply(rtol, absolute(y))
        within = less_equal(absolute(subtract(x, y)), limit)
        result = (within & isfinite(y)) | equal(x, y)
        if equal_nan:
            result = result | (isnan(x) & isnan(y))
    return result


def array_equal(a1, a2, equal_nan=False):
    """Require identical shapes and elementwise equality."""
    try:
        a1, a2 = asarray(a1), asarray(a2)
    except (ValueError, TypeError):
        return False
    if a1.shape != a2.shape:
        return False
    same = equal(a1, a2)
    if equal_nan and a1.dtype.kind in "fcmMT" and a2.dtype.kind in "fcmMT":
        same = same | (isnan(a1) & isnan(a2))
    return builtins.bool(all(same))
