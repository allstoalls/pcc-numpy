"""Test overlap between byte ranges belonging to views of one Python buffer."""

import operator

from ._array import asarray
from ._layout import offsets
from .exceptions import TooHardError


def _bounds(a):
    low = high = a._offset * a._storage.pitch + a._storage.offset
    for n, step in zip(a.shape, a.strides, strict=True):
        extent = step * (n - 1)
        low += min(0, extent)
        high += max(0, extent)
    return low, high + a.itemsize


def _locations(a):
    # Repeated broadcast entries have exactly one address.
    shape = tuple(n if s else 1 for n, s in zip(a.shape, a._strides, strict=True))
    for index in offsets(shape, a._strides, a._offset):
        yield a._storage.offset + index * a._storage.pitch


def _overlap(a, b, max_work, conservative):
    a, b = asarray(a), asarray(b)
    if a._storage.raw is not b._storage.raw or not a.nbytes or not b.nbytes:
        return False
    low_a, high_a = _bounds(a)
    low_b, high_b = _bounds(b)
    if high_a <= low_b or high_b <= low_a:
        return False
    if max_work is None:
        max_work = 0 if conservative else -1
    budget = operator.index(max_work)
    if budget == 0:
        if conservative:
            return True
        raise TooHardError("overlap requires an exact check")
    if low_a == low_b:
        return True
    if a._storage is b._storage:
        # Native views address the same element grid. In that grid a
        # contiguous interval overlaps any view starting inside it.
        if (
            high_a - low_a == a.nbytes
            and all(s != 0 for s in a.strides)
            and low_a <= low_b < high_a
        ):
            return True
        if (
            high_b - low_b == b.nbytes
            and all(s != 0 for s in b.strides)
            and low_b <= low_a < high_b
        ):
            return True
        if a.ndim == b.ndim == 1 and abs(a.strides[0]) == abs(b.strides[0]):
            step = abs(a.strides[0])
            if step:
                return (low_b - low_a) % step == 0
    if a.size > b.size:
        a, b = b, a
    # Group starts into buckets at least as wide as either element. Only
    # the same and adjacent buckets can intersect, even for record fields.
    width = max(a.itemsize, b.itemsize)
    buckets = {}
    for start in _locations(a):
        buckets.setdefault(start // width, set()).add(start)
    for start in _locations(b):
        k = start // width
        for bucket in (k, k - 1, k + 1):
            for other in buckets.get(bucket, ()):
                if budget == 0:
                    if conservative:
                        return True
                    raise TooHardError("overlap work limit reached")
                budget -= 1
                if start < other + a.itemsize and other < start + b.itemsize:
                    return True
    return False


def shares_memory(a, b, /, max_work=None):
    return _overlap(a, b, max_work, False)


def may_share_memory(a, b, /, max_work=None):
    return _overlap(a, b, max_work, True)
