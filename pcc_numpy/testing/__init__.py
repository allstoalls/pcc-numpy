"""Small assertions that run without a separate numerical installation."""

import contextlib
import unittest
import warnings
from .._array import asarray
from .._selection import broadcast_arrays, _values


def _check(actual, desired, predicate, err_msg, strict=False):
    a, b = asarray(actual), asarray(desired)
    if strict and a.dtype != b.dtype:
        raise AssertionError(f"dtype mismatch {a.dtype} != {b.dtype}")
    if a.shape != b.shape and (strict or a.ndim and b.ndim):
        raise AssertionError(f"shape mismatch {a.shape} != {b.shape}")
    a, b = broadcast_arrays(a, b)
    for i, (x, y) in enumerate(zip(_values(a), _values(b), strict=True)):
        if not predicate(x, y):
            raise AssertionError(
                f"{err_msg} differing values at flat index {i}: {x!r} != {y!r}"
            )


def assert_array_equal(actual, desired, err_msg="", verbose=True, *, strict=False):
    _check(actual, desired, lambda x, y: x == y or (x != x and y != y), err_msg, strict)


def assert_equal(actual, desired, err_msg="", verbose=True, *, strict=False):
    if isinstance(actual, dict) and isinstance(desired, dict):
        if actual.keys() != desired.keys():
            raise AssertionError("dictionary keys differ")
        for k in actual:
            assert_equal(actual[k], desired[k], err_msg, verbose, strict=strict)
    elif isinstance(actual, (tuple, list)) and isinstance(desired, (tuple, list)):
        if len(actual) != len(desired):
            raise AssertionError("sequence lengths differ")
        for a, b in zip(actual, desired):
            assert_equal(a, b, err_msg, verbose, strict=strict)
    else:
        assert_array_equal(actual, desired, err_msg, verbose, strict=strict)


def assert_allclose(
    actual,
    desired,
    rtol=1e-7,
    atol=0,
    equal_nan=True,
    err_msg="",
    verbose=True,
    *,
    strict=False,
):
    def close(x, y):
        if x == y:
            return True
        if x != x or y != y:
            return equal_nan and x != x and y != y
        return abs(y) != float("inf") and abs(x - y) <= atol + rtol * abs(y)

    _check(actual, desired, close, err_msg, strict)


def assert_almost_equal(actual, desired, decimal=7, err_msg="", verbose=True):
    assert_allclose(actual, desired, 0, 1.5 * 10**-decimal, err_msg=err_msg)


def assert_array_almost_equal(actual, desired, decimal=6, err_msg="", verbose=True):
    assert_almost_equal(actual, desired, decimal, err_msg, verbose)


def assert_array_less(x, y, err_msg="", verbose=True, *, strict=False):
    _check(x, y, lambda a, b: a < b or a != a and b != b, err_msg, strict)


def assert_(val, msg=""):
    if not val:
        raise AssertionError(msg() if callable(msg) else msg)


def assert_raises(exception_class, *args, **kwargs):
    return unittest.TestCase().assertRaises(exception_class, *args, **kwargs)


def assert_raises_regex(exception_class, expected_regexp, *args, **kwargs):
    return unittest.TestCase().assertRaisesRegex(
        exception_class, expected_regexp, *args, **kwargs
    )


@contextlib.contextmanager
def _warns(category):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        yield
    if category is None and seen:
        raise AssertionError(f"unexpected warning {seen[0].message}")
    if category is not None and not any(issubclass(w.category, category) for w in seen):
        raise AssertionError(f"no {category.__name__} raised")


def assert_warns(warning_class, *args, **kwargs):
    if not args:
        return _warns(warning_class)
    with _warns(warning_class):
        return args[0](*args[1:], **kwargs)


def assert_no_warnings(*args, **kwargs):
    return assert_warns(None, *args, **kwargs)
