# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause


# numpy/_core/arrayprint.py
class BoolFormat:
    def __init__(self, data, **kwargs):
        # add an extra space so " True" and "False" have the same length and
        # array elements align nicely when printed, except in 0d arrays
        self.truestr = " True" if data.shape != () else "True"

    def __call__(self, x):
        return self.truestr if x else "False"


def _get_legacy_print_mode():
    from .printoptions import format_options

    return format_options.get()["legacy"]
