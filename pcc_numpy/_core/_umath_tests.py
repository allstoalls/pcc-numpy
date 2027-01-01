"""Python dispatch and generalized-ufunc test helpers."""

from .._gufunc import parse_signature as _parse
from .._ufunc import ufunc as _ufunc
from .._ops import matmul as matmul
import operator as _operator


test_signature = _parse


def test_dispatch():
    from ._multiarray_umath import __cpu_dispatch__, __cpu_features__

    active = [name for name in reversed(__cpu_dispatch__) if __cpu_features__[name]]
    names = ["func_" + name for name in active] + ["func"]
    suffix = "_" + active[0] if active else ""
    return {
        "func": names[0],
        "var": "var" + suffix,
        "all": names,
        "func_xb": names[0] if active else "nobase",
        "var_xb": "var" + suffix if active else "nobase",
    }


def euclidean_pdist(a, out=None):
    """Pairwise distances along the last two axes, packed by upper triangle."""
    from .._array import asarray, empty
    from .._elementary import sqrt
    from .._layout import offsets

    a = asarray(a)
    if a.ndim < 2:
        raise ValueError("euclidean_pdist expects a matrix of points")
    n, width = a.shape[-2:]
    shape = a.shape[:-2] + (n * (n - 1) // 2,)
    if out is None or out.shape != shape:
        raise ValueError("incorrect output shape for pairwise distances")
    result = empty(shape, dtype="f" if a.dtype.char == "f" else "d")
    row, col = a._strides[-2:]
    data = a._storage
    pos = 0
    for base in offsets(a.shape[:-2], a._strides[:-2], a._offset):
        for i in range(n):
            left = base + i * row
            for j in range(i + 1, n):
                right = base + j * row
                square = 0.0
                for k in range(width):
                    difference = float(data[left + k * col]) - float(
                        data[right + k * col]
                    )
                    square += difference * difference
                result._storage[pos] = sqrt(square)
                pos += 1
    out[...] = result
    return out


_pickleable_module_global_ufunc = _ufunc(
    "_pickleable_module_global_ufunc", 2, function=_operator.add
)
_pickleable_module_global_ufunc.__module__ = __name__


def _result(value, out):
    if out is None:
        return value
    if out.shape != value.shape:
        raise ValueError("incorrect shape for output")
    out[...] = value
    return out


def matrix_multiply(a, b, out=None, *, axes=None):
    from .. import asarray
    from .._gufunc import prepare

    operands, restore = prepare((asarray(a), asarray(b)), (2, 2), 2, axes=axes)
    return _result(restore(matmul(*operands)), out)


def cross1d(a, b, out=None):
    from .. import asarray, cross

    a, b = asarray(a), asarray(b)
    if a.shape[-1:] != (3,) or b.shape[-1:] != (3,):
        raise ValueError("the vector dimension must have size 3")
    return _result(cross(a, b), out)


def innerwt(a, b, w, out=None, *, axis=-1, keepdims=False):
    from .. import asarray
    from .._gufunc import prepare

    (a, b, w), restore = prepare(
        tuple(map(asarray, (a, b, w))), (1, 1, 1), 0, axis=axis, keepdims=keepdims
    )
    if a.shape[-1] != b.shape[-1] or a.shape[-1] != w.shape[-1]:
        raise ValueError("core dimensions must agree")
    return _result(restore((a * b * w).sum(axis=-1)), out)


def cumsum(a, out=None, *, axis=-1):
    from .. import asarray, cumsum

    return _result(cumsum(asarray(a), axis=axis), out)


def conv1d_full(x, y, out=None):
    from .. import (
        asarray,
        broadcast_shapes,
        broadcast_to,
        convolve,
        empty,
        ndindex,
        result_type,
    )

    x, y = asarray(x), asarray(y)
    if not x.ndim or not y.ndim:
        raise ValueError("both inputs must have a core dimension")
    m, n = x.shape[-1], y.shape[-1]
    if not m and not n:
        raise ValueError("both inputs have core dimension 0")
    batch = broadcast_shapes(x.shape[:-1], y.shape[:-1])
    shape = batch + (m + n - 1,)
    if out is not None and out.shape != shape:
        raise ValueError("output core dimension does not equal m + n - 1")
    a, b = broadcast_to(x, batch + (m,)), broadcast_to(y, batch + (n,))
    result = empty(shape, dtype=result_type(x, y))
    for key in ndindex(batch):
        result[key] = convolve(a[key], b[key]) if m and n else 0
    return _result(result, out)


def inner1d(x, y, out=None, *, axis=None, axes=None, keepdims=False):
    from .. import asarray
    from .._gufunc import prepare
    from .._ufunc import _MISSING, _override

    if axis is not None and axes is not None:
        raise TypeError("only one of axis and axes may be given")
    options = {
        k: v for k, v in (("out", out), ("axis", axis), ("axes", axes)) if v is not None
    }
    if keepdims:
        options["keepdims"] = True
    override = _override(inner1d, "__call__", (x, y), options)
    if override is not _MISSING:
        return override
    (a, b), restore = prepare(
        (asarray(x), asarray(y)), (1, 1), 0, axis=axis, axes=axes, keepdims=keepdims
    )
    if a.shape[-1] != b.shape[-1]:
        raise ValueError("the inner dimensions must agree")
    return _result(restore((a * b).sum(axis=-1)), out)


def inner1d_no_doc(x, y, out=None):
    """(i),(i)->()"""
    from .. import asarray

    return _result((asarray(x) * asarray(y)).sum(axis=-1), out)


class _IndexedNegative(_ufunc):
    def at(self, a, indices):
        """NumPy's indexed loop marks update four so dispatch is observable.

        See numpy/_core/src/umath/_umath_tests.c.src in NumPy 2.4.4.
        """
        from .._advanced import indexed_positions

        _, targets = indexed_positions(a, indices)
        for i, pos in enumerate(targets):
            a._storage[pos] = -200 if i == 3 else -a._storage[pos]


indexed_negative = _IndexedNegative("negative", 1)


def _fail(*args):
    """The upstream test loops deliberately signal an error on every call."""
    raise RuntimeError("How unexpected :)!")


always_error = _ufunc("always_error", 2, function=_fail)
always_error_unary = _ufunc("always_error_unary", 1, function=_fail)
always_error_gufunc = _ufunc("always_error_gufunc", 2, function=_fail)
always_error_gufunc.signature = "(n),()->(n)"
