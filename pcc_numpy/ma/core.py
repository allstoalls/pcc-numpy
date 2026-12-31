# Adapted from NumPy 2.4.4. See licenses/NUMPY-MA.txt.
# Copyright (c) 2006, University of Georgia and Pierre G.F. Gerard-Marchant. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause


import builtins


# numpy/ma/core.py
class MaskedArrayFutureWarning(FutureWarning):
    pass


class MAError(Exception):
    """Class for masked array related errors."""

    pass


class MaskError(MAError):
    """Class for mask related errors."""

    pass


def is_string_or_list_of_strings(val):
    return isinstance(val, str) or (
        isinstance(val, list) and val and builtins.all(isinstance(s, str) for s in val)
    )
