# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause


import warnings


# numpy/lib/_utils_impl.py
def safe_eval(source):
    """Protected string evaluation."""

    # Deprecated in NumPy 2.0, 2023-07-11
    warnings.warn(
        "`safe_eval` is deprecated. Use `ast.literal_eval` instead. "
        "Be aware of security implications, such as memory exhaustion "
        "based attacks (deprecated in NumPy 2.0)",
        DeprecationWarning,
        stacklevel=2,
    )

    # Local import to speed up numpy's import time.
    import ast

    return ast.literal_eval(source)


from .format import drop_metadata as drop_metadata
