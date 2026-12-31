# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause


from itertools import product

from ._array import arange, asarray


# numpy/lib/_index_tricks_impl.py
class ndindex:
    """An N-dimensional iterator object to index arrays."""

    def __init__(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        if min(shape, default=0) < 0:
            raise ValueError("negative dimensions are not allowed")
        self._iter = product(*map(range, shape))

    def __iter__(self):
        return self

    def __next__(self):
        """Standard iterator method, updates the index and returns the index tuple."""
        return next(self._iter)


class ndenumerate:
    """Multidimensional index iterator."""

    def __init__(self, arr):
        self.iter = asarray(arr).flat

    def __next__(self):
        """Standard iterator method, returns the index tuple and array value."""
        return self.iter.coords, next(self.iter)

    def __iter__(self):
        return self


# Written by Konrad Hinsen, with changes by T. Oliphant.
class IndexExpression:
    """A nicer way to build up index tuples for arrays."""

    __slots__ = ("maketuple",)

    def __init__(self, maketuple):
        self.maketuple = maketuple

    def __getitem__(self, item):
        if self.maketuple and not isinstance(item, tuple):
            return (item,)
        else:
            return item


index_exp = IndexExpression(maketuple=True)
s_ = IndexExpression(maketuple=False)


def diag_indices(n, ndim=2):
    """Return the indices to access the main diagonal of an array."""
    idx = arange(n)
    return (idx,) * ndim
