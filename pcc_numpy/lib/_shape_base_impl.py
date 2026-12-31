# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause


import warnings


# numpy/lib/_shape_base_impl.py
def get_array_wrap(*args):
    """Find the wrapper for the array with the highest priority."""

    # Deprecated in NumPy 2.0, 2023-07-11
    warnings.warn(
        "`get_array_wrap` is deprecated. (deprecated in NumPy 2.0)",
        DeprecationWarning,
        stacklevel=2,
    )

    wrappers = sorted(
        (getattr(x, "__array_priority__", 0), -i, x.__array_wrap__)
        for i, x in enumerate(args)
        if hasattr(x, "__array_wrap__")
    )
    if wrappers:
        return wrappers[-1][-1]
    return None
