# Adapted from NumPy 2.4.4. See licenses/NUMPY-MA.txt.
# Copyright (c) 2006, University of Georgia and Pierre G.F. Gerard-Marchant. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause


from .._array import ndarray


# numpy/ma/extras.py
def issequence(seq):
    """Is seq a sequence (ndarray, list or tuple)?"""
    return isinstance(seq, (ndarray, tuple, list))


def flatten_inplace(seq):
    """Flatten a sequence in place."""
    k = 0
    while k != len(seq):
        while isinstance(seq[k], (tuple, list, ndarray)):
            seq[k : (k + 1)] = seq[k]
            if k == len(seq):
                return seq
        k += 1
    return seq
