"""Bounds and exact byte overlap for strided views of a Python buffer."""

import operator
import sys
from math import gcd

from ._array import asarray
from .exceptions import TooHardError


def _bounds(a):
    low = high = a._offset * a._storage.pitch + a._storage.offset
    for n, step in zip(a.shape, a.strides, strict=True):
        extent = step * (n - 1)
        low += min(0, extent)
        high += max(0, extent)
    return low, high + a.itemsize


def _solve(terms, target, *, budget=-1, distinct=False):
    """Find indices giving a particular byte displacement within a view.

    Each remaining prefix spans at most its total extent, on a grid given
    by its stride gcd. Intersecting those restrictions with the last axis
    leaves one arithmetic progression to search, even for very large axes.
    """
    if target < 0:
        return None
    answer = [0] * len(terms)
    axes = []
    for i, (stride, limit) in enumerate(terms):
        if stride < 0 or limit < 0:
            raise ValueError("negative coefficient or upper bound")
        if not limit:
            continue
        if not stride:
            if distinct:
                answer[i] = 1 if limit == 1 else 0
                distinct = False
            continue
        axes.append((stride, limit, i))
    if not axes:
        return tuple(answer) if not target and not distinct else None

    # Eliminate the smallest strides first, so each residual grid is as
    # coarse as possible. Precompute the congruences once per axis.
    axes.sort(reverse=True)
    extent = grid = 0
    stages = []
    for stride, limit, i in axes:
        unit = gcd(stride, grid)
        step = grid // unit
        inverse = pow(stride // unit, -1, step) if step > 1 else 0
        stages.append((stride, limit, i, extent, unit, step, inverse))
        extent += stride * limit
        grid = unit
    if target > extent or target % grid:
        return None

    def search(k, rest, need_difference):
        nonlocal budget
        if budget == 0:
            raise TooHardError("overlap work limit reached")
        stride, limit, i, previous, unit, step, inverse = stages[k]
        if k == 0:
            answer[i] = rest // stride
            return not need_difference or answer[i] != limit // 2
        low = max(0, (rest - previous + stride - 1) // stride)
        high = min(limit, rest // stride)
        first = low + (rest // unit * inverse - low) % step
        if first > high:
            budget -= 1
            return False
        last = high - (high - first) % step
        for x in range(last, first - 1, -step):
            answer[i] = x
            if search(k - 1, rest - x * stride, need_difference and x == limit // 2):
                return True
            if k == 1:
                # Only the excluded midpoint could fail on the final pair.
                budget -= 1
        return False

    if search(len(axes) - 1, target, distinct):
        return tuple(answer)
    return None


def _combined(terms, target):
    """Equal strides can share a counter. Trim unreachable coordinates."""
    limits = {}
    for step, upper in terms:
        if step and upper and step <= target:
            limits[step] = min(target // step, limits.get(step, 0) + upper)
    return tuple(limits.items())


def _terms(a):
    return [(abs(s), n - 1) for n, s in zip(a.shape, a.strides, strict=True)]


def internal_overlap(a, max_work=-1):
    """Whether two distinct elements can address a common byte."""
    a = asarray(a)
    if a.size < 2 or not a.itemsize:
        return False
    # Translate the difference of two indices to nonnegative coordinates.
    # Their midpoint always represents the same element, so exclude it.
    terms = _terms(a) + [(1, a.itemsize - 1)]
    target = sum(step * limit for step, limit in terms)
    return (
        _solve([(s, 2 * n) for s, n in terms], target, budget=max_work, distinct=True)
        is not None
    )


def _overlap(a, b, max_work, conservative):
    a, b = asarray(a), asarray(b)
    if max_work is None:
        max_work = 0 if conservative else -1
    budget = operator.index(max_work)
    if not -sys.maxsize - 1 <= budget <= sys.maxsize:
        raise OverflowError("max_work does not fit in a Python index")
    if not a.nbytes or not b.nbytes:
        return False
    left, right = a._storage.raw, b._storage.raw
    low_a, high_a = _bounds(a)
    low_b, high_b = _bounds(b)
    if left is not right:
        # Separate views returned by frombuffer can start at different
        # positions in one allocation. Compare them on the same byte grid.
        if not isinstance(left, memoryview) and not isinstance(right, memoryview):
            return False
        if isinstance(left, list) or isinstance(right, list):
            return False
        from .ctypeslib import _buffer_address

        delta = _buffer_address(right) - _buffer_address(left)
        low_b += delta
        high_b += delta
    if high_a <= low_b or high_b <= low_a:
        return False
    if budget == 0:
        if conservative:
            return True
        raise TooHardError("overlap requires an exact check")
    # Walk a forwards from its lowest byte and b backwards from its highest.
    # Include offsets inside both elements, e.g. for unaligned record fields.
    target = min(high_b - low_a, high_a - low_b) - 1
    terms = _terms(a) + _terms(b) + [(1, a.itemsize + b.itemsize - 2)]
    try:
        return _solve(_combined(terms, target), target, budget=budget) is not None
    except TooHardError:
        if conservative:
            return True
        raise


def shares_memory(a, b, /, max_work=None):
    return _overlap(a, b, max_work, False)


def may_share_memory(a, b, /, max_work=None):
    return _overlap(a, b, max_work, True)
