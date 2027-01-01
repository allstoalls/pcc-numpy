# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# SPDX-License-Identifier: BSD-3-Clause

"""Small assertions that run without a separate numerical installation."""

import contextlib
import unittest
import warnings
from .._array import asarray
from .._selection import broadcast_arrays, _values


def _check(actual, desired, predicate, err_msg, strict=False):
    def operand(x):
        # Do not lose low bits by promoting mixed signed/unsigned Python
        # integers to double before comparing reference vectors.
        if (
            not strict
            and isinstance(x, (list, tuple))
            and (asarray(desired if x is actual else actual).dtype.kind in "iu")
            and any(type(v) is int and abs(v) >= 2**53 for v in x)
            and all(type(v) is int for v in x)
        ):
            return asarray(x, dtype=object)
        return asarray(x)

    a, b = operand(actual), operand(desired)
    if hasattr(actual, "_mask") and hasattr(desired, "_mask"):
        assert_array_equal(actual.mask, desired.mask, err_msg=err_msg)
        a, b = asarray(actual.filled(0)), asarray(desired.filled(0))
    if strict and a.dtype != b.dtype:
        raise AssertionError(f"dtype mismatch {a.dtype} != {b.dtype}")
    if a.shape != b.shape and (strict or a.ndim and b.ndim):
        raise AssertionError(
            f"\nArrays are not equal{': ' + err_msg if err_msg else ''}\n\n(shapes {a.shape}, {b.shape} mismatch)\n ACTUAL: {actual!r}\n DESIRED: {desired!r}"
        )
    # Mixed floating and integer comparisons use the same common dtype
    # as equal. Two integral arrays always retain their exact values.
    if {a.dtype.kind, b.dtype.kind} in ({"f", "i"}, {"f", "u"}) or (
        a.dtype.kind == b.dtype.kind
        and a.dtype.kind in "mM"
        and a.dtype.unit != b.dtype.unit
    ):
        from .._dtype import promote_types

        dt = promote_types(a.dtype, b.dtype)
        a, b = a.astype(dt, copy=False), b.astype(dt, copy=False)
    if a.dtype.kind in "mM" and b.dtype.kind in "mM" and a.dtype.kind != b.dtype.kind:
        raise AssertionError("datetime and timedelta values cannot be equal")
    a, b = broadcast_arrays(a, b)
    for i, (x, y) in enumerate(zip(_values(a), _values(b), strict=True)):
        if not predicate(x, y):
            raise AssertionError(
                f"{err_msg} differing values at flat index {i}: {x!r} != {y!r}"
            )


def assert_array_equal(actual, desired, err_msg="", verbose=True, *, strict=False):
    from ..char import chararray

    if isinstance(actual, chararray) or isinstance(desired, chararray):
        a, b = np.asanyarray(actual), np.asanyarray(desired)
        if (
            (strict and a.dtype != b.dtype)
            or (a.shape != b.shape and (strict or a.ndim and b.ndim))
            or not (a == b).all()
        ):
            raise AssertionError("Arrays are not equal " + err_msg)
        return
    _check(
        actual,
        desired,
        lambda x, y: x is y or x == y or (x != x and y != y),
        err_msg,
        strict,
    )


def assert_equal(actual, desired, err_msg="", verbose=True, *, strict=False):
    if type(actual) is int and type(desired) is int:
        if actual != desired:
            raise AssertionError(f"{err_msg} {actual} != {desired}")
        return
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


from ._support import (
    _gen_alignment_data as _gen_alignment_data,
    _glibc_older_than as _glibc_older_than,
    requires_memory as requires_memory,
    KnownFailureException,
    IgnoreException,
    assert_string_equal,
    print_assert_equal,
    runstring,
    rundocs,
    decorate_methods,
    tempdir,
    temppath,
    clear_and_catch_warnings,
    suppress_warnings,
    break_cycles,
    run_threaded,
    build_err_msg,
    assert_approx_equal,
    IS_PYPY,
)

__all__ = [
    "BLAS_SUPPORTS_FPE",
    "HAS_LAPACK64",
    "HAS_REFCOUNT",
    "IS_64BIT",
    "IS_EDITABLE",
    "IS_INSTALLED",
    "IS_MUSL",
    "IS_PYPY",
    "IS_PYSTON",
    "IS_WASM",
    "IgnoreException",
    "KnownFailureException",
    "NOGIL_BUILD",
    "NUMPY_ROOT",
    "SkipTest",
    "TestCase",
    "assert_",
    "assert_allclose",
    "assert_almost_equal",
    "assert_approx_equal",
    "assert_array_almost_equal",
    "assert_array_almost_equal_nulp",
    "assert_array_compare",
    "assert_array_equal",
    "assert_array_less",
    "assert_array_max_ulp",
    "assert_equal",
    "assert_no_gc_cycles",
    "assert_no_warnings",
    "assert_raises",
    "assert_raises_regex",
    "assert_string_equal",
    "assert_warns",
    "break_cycles",
    "build_err_msg",
    "check_support_sve",
    "clear_and_catch_warnings",
    "decorate_methods",
    "jiffies",
    "measure",
    "memusage",
    "overrides",
    "print_assert_equal",
    "run_threaded",
    "rundocs",
    "runstring",
    "suppress_warnings",
    "tempdir",
    "temppath",
    "verbose",
]
from . import overrides
import gc
import sys
import sysconfig
import time
from pathlib import Path
from .._storage import float_bits

np = sys.modules[__package__.rpartition(".")[0]]
TestCase = unittest.TestCase
SkipTest = unittest.SkipTest
NUMPY_ROOT = Path(np.__file__).parent
IS_INSTALLED = "site-packages" in NUMPY_ROOT.parts
IS_EDITABLE = not IS_INSTALLED
IS_64BIT = sys.maxsize > 2**32
IS_PYSTON = hasattr(sys, "pyston_version_info")
IS_WASM = sys.platform in ("emscripten", "wasi")
IS_MUSL = "musl" in getattr(sys.implementation, "_multiarch", "")
NOGIL_BUILD = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
HAS_REFCOUNT = hasattr(sys, "getrefcount") and not NOGIL_BUILD
HAS_LAPACK64 = BLAS_SUPPORTS_FPE = False
verbose = 0


def check_support_sve():
    path = Path("/proc/cpuinfo")
    return path.exists() and "sve" in path.read_text().split()


def jiffies():
    return int(time.process_time() * 100)


def memusage():
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else 1024 * peak


def measure(code_str, times=1, label=None):
    frame = sys._getframe(1)
    code = compile(code_str, "<measure>", "exec")
    start = jiffies()
    for _ in range(times):
        exec(code, frame.f_globals, frame.f_locals)
    return jiffies() - start


@contextlib.contextmanager
def _cycles():
    break_cycles()
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
        n = gc.collect()
        if n:
            raise AssertionError(f"collected {n} objects in reference cycles")
    finally:
        if enabled:
            gc.enable()


def assert_no_gc_cycles(*args, **kw):
    if not args:
        return _cycles()
    with _cycles():
        return args[0](*args[1:], **kw)


def assert_array_compare(
    comparison,
    x,
    y,
    err_msg="",
    verbose=True,
    header="",
    precision=6,
    equal_nan=True,
    equal_inf=True,
    *,
    strict=False,
):
    import operator

    def check(a, b):
        if equal_nan and a != a and b != b:
            return True
        if comparison is operator.eq:
            return a == b
        if (
            equal_inf
            and isinstance(a, (float, complex))
            and a == b
            and abs(a) == float("inf")
        ):
            return True
        if isinstance(a, (int, float, complex)) and isinstance(
            b, (int, float, complex)
        ):
            return asarray(comparison(asarray([a]), asarray([b]))).all()
        return comparison(a, b)

    _check(x, y, check, header + " " + err_msg, strict)


def assert_array_max_ulp(a, b, maxulp=1, dtype=None):
    x, y = broadcast_arrays(a, b)
    t = np.dtype(dtype) if dtype is not None else np.result_type(x, y)
    if t.kind != "f" or t.itemsize not in (2, 4, 8):
        raise ValueError("expected real binary floating point")
    high = 1 << (t.itemsize * 8 - 1)

    def signed(x):
        bits = float_bits(x, t.itemsize)
        return high - bits if bits >= high else bits

    distances = [
        0 if u != u and v != v else abs(signed(u) - signed(v))
        for u, v in zip(_values(x), _values(y))
    ]
    if any(d > maxulp for d in distances):
        raise AssertionError(f"arrays differ by up to {max(distances)} ULPs")
    return np.array(distances, float).reshape(x.shape)


def assert_array_almost_equal_nulp(x, y, nulp=1):
    x, y = broadcast_arrays(x, y)
    t = np.result_type(x, y)
    if t.kind == "c":
        return assert_allclose(x, y, rtol=np.finfo(t).eps * nulp)
    assert_array_max_ulp(x, y, nulp, dtype=t if t.kind == "f" else float)


def _assert_valid_refcount(op):
    """
    Check that ufuncs don't mishandle refcount of object `1`.
    Used in a few regression tests.
    """
    if not HAS_REFCOUNT:
        return True

    import gc

    import sys

    np = sys.modules[__package__.rpartition(".")[0]]

    b = np.arange(100 * 100).reshape(100, 100)
    c = b
    i = 1

    gc.disable()
    try:
        rc = sys.getrefcount(i)
        for j in range(15):
            d = op(b, c)
        assert_(sys.getrefcount(i) >= rc)
    finally:
        gc.enable()
