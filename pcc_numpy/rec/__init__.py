# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause


from collections import Counter


# numpy/_core/records.py
def find_duplicate(list):
    """Find duplication in a list, return a list of duplicated elements"""
    return [item for item, counts in Counter(list).items() if counts > 1]


def __getattr__(name):
    if name in ("record", "recarray"):
        from .. import _classes

        return getattr(_classes, name)
    raise AttributeError(name)
