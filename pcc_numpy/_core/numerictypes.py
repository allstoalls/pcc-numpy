# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause


# numpy/_core/numerictypes.py
def issubclass_(arg1, arg2):
    """Determine if a class is a subclass of a second class."""
    try:
        return issubclass(arg1, arg2)
    except TypeError:
        return False
