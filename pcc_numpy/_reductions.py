"""Reductions and scans over arbitrary strided views, without materializing transposes."""

import builtins
import warnings

from . import _ops as ops
from ._array import asarray, ndarray
from ._globals import _NoValue
from ._axes import normalize_axis_index, normalize_axis_tuple
from ._dtype import dtype as descriptor
from ._elementary import nan, sqrt
from ._errors import report
from ._layout import broadcast_strides, offsets, size_of
from ._loops import LOGICAL, loop_types
from ._ufunc import _MISSING, _run, finish, output_tuple

__all__ = [
    "all",
    "amax",
    "amin",
    "any",
    "argmax",
    "argmin",
    "average",
    "count_nonzero",
    "cumprod",
    "cumsum",
    "cumulative_prod",
    "cumulative_sum",
    "max",
    "mean",
    "median",
    "min",
    "nanargmax",
    "nanargmin",
    "nancumprod",
    "nancumsum",
    "nanmax",
    "nanmean",
    "nanmedian",
    "nanmin",
    "nanprod",
    "nanstd",
    "nansum",
    "nanvar",
    "prod",
    "ptp",
    "std",
    "sum",
    "var",
]


def accumulator_dtype(f, source, requested):
    if source.kind == "M" and f.__name__ == "subtract":
        raise TypeError(
            "the resolved dtypes are not compatible for datetime subtraction"
        )
    if f.nin != 2 or f.nout != 1 or f.signature is not None:
        raise ValueError(
            "reductions require a binary elementwise ufunc with one output"
        )
    if f._function is not None:
        return descriptor(object)
    if f.__name__ in LOGICAL:
        if requested is None:
            return descriptor(object if source.kind == "O" else bool)
        if descriptor(requested).kind not in "bO":
            raise TypeError("logical reduction requires bool or object")
        return descriptor(requested)
    if requested is not None:
        dt = descriptor(requested)
    elif f in (ops.add, ops.multiply) and source.kind in "biu" and source.itemsize < 8:
        dt = descriptor("L" if source.kind == "u" else "l")
    else:
        dt = source.newbyteorder("=")
    _, types = loop_types(f.__name__, (dt, dt), dt, requested)
    if dt.kind == "\0" and types[0] != dt:
        raise TypeError("the resolved dtypes are not compatible for reduction")
    if types[0].kind == "b" and dt.kind != "b":
        raise TypeError("no matching reduction loop")
    return types[0]


def _axes(a, axis):
    if axis is None:
        return tuple(range(a.ndim))
    if not a.ndim and isinstance(axis, int) and axis in (-1, 0):
        return ()
    return tuple(sorted(normalize_axis_tuple(axis, a.ndim)))


def _shape(a, axes, keepdims):
    return tuple(
        1 if i in axes else n
        for i, n in enumerate(a.shape)
        if keepdims or i not in axes
    )


def _values(a, inner, steps, start, mask, mask_steps, mask_start):
    data = offsets(inner, steps, start)
    if mask is None:
        for i in data:
            yield a._storage[i]
    else:
        for i, j in zip(data, offsets(inner, mask_steps, mask_start), strict=True):
            if mask._storage[j]:
                yield a._storage[i]


def _groups(a, axes, where, *, null_marker=None):
    """Walk independent outputs and reduce each selected set of axes in C order."""
    keep = tuple(i for i in range(a.ndim) if i not in axes)
    inner = tuple(a.shape[i] for i in axes)
    outer = tuple(a.shape[i] for i in keep)
    steps = tuple(a._strides[i] for i in axes)
    bases = offsets(outer, tuple(a._strides[i] for i in keep), a._offset)
    if where is True:
        for start in bases:
            if (
                null_marker is not None
                and getattr(a._storage.raw, "_table", None) is not None
            ):
                slots = a._storage.raw
                yield (
                    null_marker if slots.is_null(i) else slots[i]
                    for i in offsets(inner, steps, start)
                )
            else:
                yield _values(a, inner, steps, start, None, (), 0)
    else:
        mask = asarray(where)
        if isinstance(where, ndarray) and mask.dtype.kind != "b":
            raise TypeError("where array must be boolean")
        strides = broadcast_strides(mask.shape, mask._strides, a.shape)
        mask_steps = tuple(strides[i] for i in axes)
        mask_bases = offsets(outer, tuple(strides[i] for i in keep), mask._offset)
        for start, m in zip(bases, mask_bases, strict=True):
            yield _values(a, inner, steps, start, mask, mask_steps, m)


def _pairwise(values, n, dt, flags=None):
    """Eight partial sums per block and a balanced tree over contiguous blocks."""

    def plus(x, y):
        value = dt.convert(x + y, casting=True)
        if flags is not None:
            if value != value and x == x and y == y:
                flags.add("invalid")
            elif (
                abs(value) == float("inf")
                and abs(x) != float("inf")
                and abs(y) != float("inf")
            ):
                flags.add("over")
        return value

    if dt.kind == "O":
        result = next(values)
        for value in values:
            result += value
        return result
    if n < 8:
        result = complex(-0.0, -0.0) if dt.kind == "c" else -0.0
        for _ in range(n):
            result = plus(result, next(values))
        return result
    if n > 128:
        cut = (n // 2) // 8 * 8
        return plus(
            _pairwise(values, cut, dt, flags), _pairwise(values, n - cut, dt, flags)
        )
    lanes = [dt.convert(next(values), casting=True) for _ in range(8)]
    for i in range(8, n - n % 8):
        lanes[i % 8] = plus(lanes[i % 8], next(values))
    while len(lanes) > 1:
        lanes = [plus(lanes[i], lanes[i + 1]) for i in range(0, len(lanes), 2)]
    result = lanes[0]
    for _ in range(n % 8):
        result = plus(result, next(values))
    return result


def _fold(f, values, dt, start, flags):
    acc = start
    for value in values:
        x = (
            value
            if dt.kind == "T" and f is ops.multiply
            else dt.convert(value, casting=True)
        )
        if acc is _MISSING:
            acc = x
        else:
            acc = dt.convert(_run(f, (acc, x), dt, flags), casting=True)
    if acc is _MISSING:
        raise ValueError(
            f"zero-size array to reduction operation {f.__name__} which has no identity"
        )
    return acc


def _finish_reduction(source, result, axis, dest):
    if (
        dest is None
        and not isinstance(source, ndarray)
        and hasattr(source, "__array_wrap__")
        and not hasattr(source, "dtype")
    ):
        from ._ufunc import _wrap_output

        return _wrap_output(source, result, None, not result.ndim)
    if dest is not None or not isinstance(source, ndarray) or type(source) is ndarray:
        return finish(result, dest)
    from ._classes import matrix

    if isinstance(source, matrix):
        if not result.ndim:
            return result[()]
        if result.ndim == 1 and axis in (1, -1, (1,), (-1,)):
            result = result.reshape(-1, 1)
        return result.view(matrix)
    if type(source).__getitem__ is ndarray.__getitem__:
        return source.__array_wrap__(result, None, not result.ndim)
    return finish(result, dest)


def reduce(f, array, axis, dtype, out, keepdims, initial, where):
    a = asarray(array)
    axes = _axes(a, axis)
    if len(axes) > 1 and not f._reorderable:
        raise ValueError(f"{f.__name__} is not reorderable")
    dest = output_tuple(None if out is Ellipsis else out, 1)[0]
    if f is ops.add and a.dtype.kind in "SU" and dtype is None:
        raise TypeError("the resolved dtypes are not compatible for add.reduce")
    string_product = (
        f is ops.multiply and dtype is not None and descriptor(dtype).kind == "T"
    )
    dt = descriptor(dtype) if string_product else accumulator_dtype(f, a.dtype, dtype)
    if initial is _NoValue:
        initial = _MISSING
    if initial is _MISSING and dt.kind == "T" and f is ops.add:
        initial = ""
    if initial is _MISSING:
        # Non-empty object loops begin with a real element. The arithmetic
        # identity may be the wrong Python type (e.g. 0 plus a string).
        initial = None if dt.kind == "O" and a.size and where is True else f.identity
    if initial is None and where is not True:
        raise ValueError(
            "a reduction without an identity requires initial when using where"
        )
    start = _MISSING if initial is None else dt.convert(initial, casting=True)
    count = size_of(tuple(a.shape[i] for i in axes))
    if count == 0 and start is _MISSING:
        raise ValueError(f"empty reduction with no identity for {f.__name__}")
    result = ndarray(_shape(a, axes, keepdims), dt)
    if dest is not None and result.shape != dest.shape:
        raise ValueError(
            f"output shape does not match reduction operation {f.__name__}"
        )
    if (
        f is ops.logical_or
        and dt.kind == "b"
        and start is False
        and where is True
        and len(axes) == a.ndim
        and a.dtype.kind in "biufc"
        and a.flags.forc
        and a._storage.pitch == a.itemsize
        and isinstance(a._storage.raw, bytearray)
    ):
        # An all-zero byte span is false for every numeric format, including
        # complex components. Negative zero still uses the typed path below.
        begin = a._storage.offset + a._offset * a.itemsize
        if a._storage.raw.count(0, begin, begin + a.nbytes) == a.nbytes:
            return _finish_reduction(array, result, axis, dest)
    if (
        where is True
        and a._storage.typed is not None
        and len(axes) == a.ndim
        and (a.flags.c_contiguous or a.flags.f_contiguous)
        and start is not _MISSING
        and (
            a.dtype.kind == "b"
            and (
                f is ops.add
                and dt.kind in "iu"
                or f in (ops.logical_and, ops.logical_or)
                and dt.kind == "b"
            )
            or f is ops.add
            and a.dtype.kind in "iu"
            and dt.char == "d"
            and start == 0
            and count > 0
            and count * ((1 << (8 * a.itemsize)) - 1) <= 2**53
        )
    ):
        if a.dtype.kind == "b":
            # The truth of a bool view depends on all eight bits of its byte.
            raw = memoryview(a._storage.raw)[a._offset : a._offset + count]
            if f is ops.logical_and:
                value = start and builtins.all(raw)
            elif f is ops.logical_or:
                value = start or builtins.any(raw)
            else:
                value = start + builtins.sum(1 for v in raw if v)
        else:
            # The bound above guarantees every partial sum is exactly
            # representable in binary64, independent of reduction order.
            values = a._storage.typed[a._offset : a._offset + count]
            value = builtins.sum(values)
        result._storage[0] = dt.convert(value, casting=True)
        if out is Ellipsis and (
            type(array) is ndarray or not isinstance(array, ndarray)
        ):
            return result
        return _finish_reduction(array, result, axis, dest)
    flags = set()
    pairwise = (
        f is ops.add
        and dt.kind in "fc"
        and where is True
        and axes
        and (len(axes) == 1 or a._strides[axes[-1]] == 1)
    )
    for i, values in enumerate(_groups(a, axes, where)):
        if pairwise and count:
            work = descriptor("f") if dt.char == "e" else dt
            v = _pairwise(values, count, work, flags)
            if start is not _MISSING:
                v += start
            from ._ufunc import _store

            v = _store(v, dt, flags)
        else:
            v = _fold(f, values, dt, start, flags)
        result._storage[i] = v
    report(flags, "reduce")
    if out is Ellipsis and (type(array) is ndarray or not isinstance(array, ndarray)):
        return result
    return _finish_reduction(array, result, axis, dest)


def scan(f, array, axis, dtype, out, indices):
    a = asarray(array)
    if not a.ndim:
        raise TypeError("cannot accumulate on a scalar")
    axes = _axes(a, axis)
    if len(axes) != 1:
        name = "accumulate" if indices is None else "reduceat"
        raise ValueError(f"{name} does not allow multiple axes")
    axis = axes[0]
    dt = accumulator_dtype(f, a.dtype, dtype)
    length = a.shape[axis]
    shape = list(a.shape)
    if indices is not None:
        if isinstance(indices, ndarray) and (
            indices.dtype.kind not in "iu" or indices.ndim != 1
        ):
            raise TypeError("reduceat requires a vector of integer indices")
        indices = [i.__index__() if hasattr(i, "__index__") else i for i in indices]
        if builtins.any(
            not hasattr(i, "__index__") or i < 0 or i >= length for i in indices
        ):
            raise IndexError("reduceat index out of bounds")
        shape[axis] = len(indices)
    result = ndarray(shape, dt)
    outer = tuple(n for j, n in enumerate(shape) if j != axis)

    def bases(x):
        return offsets(outer, x._strides[:axis] + x._strides[axis + 1 :], x._offset)

    flags = set()
    step = a._strides[axis]
    stride = result._strides[axis]
    for origin, dest in zip(bases(a), bases(result), strict=True):
        if indices is None:
            acc = _MISSING
            for j in range(length):
                x = dt.convert(a._storage[origin + j * step], casting=True)
                acc = (
                    x
                    if j == 0
                    else dt.convert(_run(f, (acc, x), dt, flags), casting=True)
                )
                result._storage[dest + j * stride] = acc
        else:
            for j, start in enumerate(indices):
                stop = indices[j + 1] if j + 1 < len(indices) else length
                items = (
                    a._storage[origin + k * step]
                    for k in range(start, builtins.max(start + 1, stop))
                )
                result._storage[dest + j * stride] = _fold(
                    f, items, dt, _MISSING, flags
                )
    report(flags, f.__name__)
    return finish(result, output_tuple(out, 1)[0])


def sum(
    a, axis=None, dtype=None, out=None, keepdims=False, initial=_MISSING, where=True
):
    return ops.add.reduce(a, axis, dtype, out, keepdims, initial, where)


def prod(
    a, axis=None, dtype=None, out=None, keepdims=False, initial=_MISSING, where=True
):
    return ops.multiply.reduce(a, axis, dtype, out, keepdims, initial, where)


def all(a, axis=None, out=None, keepdims=False, *, where=True):
    return ops.logical_and.reduce(
        a, axis, dtype=bool, out=out, keepdims=keepdims, where=where
    )


def any(a, axis=None, out=None, keepdims=False, *, where=True):
    return ops.logical_or.reduce(
        a, axis, dtype=bool, out=out, keepdims=keepdims, where=where
    )


def min(a, axis=None, out=None, keepdims=False, initial=_MISSING, where=True):
    return ops.minimum.reduce(
        a, axis, out=out, keepdims=keepdims, initial=initial, where=where
    )


def max(a, axis=None, out=None, keepdims=False, initial=_MISSING, where=True):
    return ops.maximum.reduce(
        a, axis, out=out, keepdims=keepdims, initial=initial, where=where
    )


def amin(a, axis=None, out=None, keepdims=False, initial=_MISSING, where=True):
    return min(a, axis=axis, out=out, keepdims=keepdims, initial=initial, where=where)


def amax(a, axis=None, out=None, keepdims=False, initial=_MISSING, where=True):
    return max(a, axis=axis, out=out, keepdims=keepdims, initial=initial, where=where)


def ptp(a, axis=None, out=None, keepdims=False):
    return ops.subtract(
        max(a, axis, keepdims=keepdims), min(a, axis, keepdims=keepdims), out=out
    )


def _pairwise_double(values, n):
    if n < 8:
        result = -0.0
        for _ in range(n):
            result += next(values)
        return result
    if n > 128:
        cut = (n // 2) // 8 * 8
        return _pairwise_double(values, cut) + _pairwise_double(values, n - cut)
    partials = [float(next(values)) for _ in range(8)]
    for _ in range((n - 8) // 8):
        for j in range(8):
            partials[j] += next(values)
    a, b, c, d, e, f, g, h = partials
    result = ((a + b) + (c + d)) + ((e + f) + (g + h))
    for _ in range(n % 8):
        result += next(values)
    return result


def _stats(
    a,
    axis,
    dtype,
    out,
    keepdims,
    where,
    kind,
    ddof=0,
    skip_nan=False,
    center=None,
    *,
    warn_empty=True,
):
    if not skip_nan and isinstance(a, ndarray) and hasattr(a, "_mask"):
        from .ma.core import MaskedArray, _reduce

        if isinstance(a, MaskedArray):
            options = {"where": where}
            if kind != "mean":
                options.update(ddof=ddof, mean=center)
            return _reduce(kind, a, axis, dtype, out, keepdims, **options)
    source = a
    a = asarray(a)
    axes = _axes(a, axis)
    dt = (
        descriptor(dtype)
        if dtype is not None
        else (descriptor(float) if a.dtype.kind in "biu" else a.dtype.newbyteorder("="))
    )
    if skip_nan and a.dtype.kind in "fc":
        if dt.kind not in "fc" or out is not None and out.dtype.kind not in "fc":
            raise TypeError("inexact input requires an inexact dtype and output")
    if kind != "mean" and dtype is None:
        dt = dt.component
    work = descriptor("f") if dt.char == "e" and dtype is None else dt
    if dtype is None and a.dtype.kind == "c":
        work = a.dtype
    result = ndarray(_shape(a, axes, keepdims), dt)
    if center is not None:
        center = asarray(center)
        if center.shape != _shape(a, axes, True):
            raise ValueError("mean must have the shape of a keepdims reduction")
        means = iter(center.flat)
    if (
        kind == "mean"
        and center is None
        and not skip_nan
        and where is True
        and a.size
        and a._storage.typed is not None
        and work.char == "d"
        and a.dtype.kind in "iuf"
        and not ddof
    ):
        # The sum may cover tens of millions of samples. Retain only the
        # eight partials of the current block instead of boxing all values.
        count = size_of(tuple(a.shape[j] for j in axes))
        data = a._storage.typed
        if a.flags.c_contiguous and axes == tuple(range(a.ndim)):
            stream = data[a._offset : a._offset + a.size]
            total = _pairwise_double(iter(stream), count)
            result._storage[0] = total / count
            return _finish_reduction(source, result, axis, output_tuple(out, 1)[0])
        if len(axes) == 1 and a.ndim == 2 and axes[0] == 0 and a.flags.c_contiguous:
            width = a.shape[1]
            for j in range(width):
                values = data[a._offset + j :: width][:count]
                if width == 1:
                    total = _pairwise_double(iter(values), count)
                else:
                    total = 0.0
                    for v in values:
                        total += v
                result._storage[j] = total / count
            return _finish_reduction(source, result, axis, output_tuple(out, 1)[0])
    warned = False
    for i, group in enumerate(_groups(a, axes, where)):
        values = [
            work.convert(x, casting=True) for x in group if not skip_nan or x == x
        ]
        n = len(values)
        if not n or n <= ddof:
            warned = True
            value = nan
            if center is not None:
                next(means)
        else:
            mu = (
                next(means)
                if center is not None
                else _pairwise(iter(values), n, work) / n
            )
            if kind == "mean":
                value = mu
            else:
                mu = work.convert(mu, casting=True)
                squares = ((x - mu).real ** 2 + (x - mu).imag ** 2 for x in values)
                value = _pairwise(squares, n, work.component) / (n - ddof)
                if kind == "std":
                    value = (
                        value.sqrt()
                        if dt.kind == "O" and hasattr(value, "sqrt")
                        else sqrt(value)
                    )
        result._storage[i] = dt.convert(value, casting=True)
    if warned and warn_empty:
        warnings.warn(
            "Mean of empty slice"
            if kind == "mean"
            else "Degrees of freedom <= 0 for slice.",
            RuntimeWarning,
            stacklevel=3,
        )
        if kind == "mean" and not skip_nan and result.size:
            report({"invalid"}, "divide")
    return _finish_reduction(source, result, axis, output_tuple(out, 1)[0])


def mean(a, axis=None, dtype=None, out=None, keepdims=False, *, where=True):
    return _stats(a, axis, dtype, out, keepdims, where, "mean")


def _ddof(ddof, correction):
    if correction is None:
        return ddof
    if ddof != 0:
        raise ValueError("ddof and correction can't be provided simultaneously.")
    return correction


def var(
    a,
    axis=None,
    dtype=None,
    out=None,
    ddof=0,
    keepdims=False,
    *,
    where=True,
    mean=None,
    correction=None,
):
    return _stats(
        a,
        axis,
        dtype,
        out,
        keepdims,
        where,
        "var",
        _ddof(ddof, correction),
        center=mean,
    )


def std(
    a,
    axis=None,
    dtype=None,
    out=None,
    ddof=0,
    keepdims=False,
    *,
    where=True,
    mean=None,
    correction=None,
):
    return _stats(
        a,
        axis,
        dtype,
        out,
        keepdims,
        where,
        "std",
        _ddof(ddof, correction),
        center=mean,
    )


def _arg(a, axis, out, keepdims, largest, skip_nan):
    source = a
    a = asarray(a)
    axes = _axes(a, axis)
    if axis is not None and isinstance(axis, tuple):
        raise TypeError("expected a single axis")
    if builtins.any(a.shape[i] == 0 for i in axes):
        raise ValueError(
            "attempt to get argmax of an empty sequence"
            if largest
            else "attempt to get argmin of an empty sequence"
        )
    result = ndarray(_shape(a, axes, keepdims), int)
    from ._time import NAT

    null = object()
    for i, values in enumerate(_groups(a, axes, True, null_marker=null)):
        index = -1
        best = None
        has_null = False
        for j, x in enumerate(values):
            if x is null:
                has_null = True
                continue
            if x != x or (a.dtype.kind in "mM" and x == NAT):
                if skip_nan:
                    continue
                index = j
                break
            key = (x.real, x.imag) if isinstance(x, complex) else x
            if index < 0 or (key > best if largest else key < best):
                best = key
                index = j
        if index < 0 and has_null:
            index = 0
        if index < 0:
            raise ValueError("All-NaN slice encountered")
        result._storage[i] = index
    return _finish_reduction(source, result, axis, output_tuple(out, 1)[0])


def argmin(a, axis=None, out=None, *, keepdims=False):
    return _arg(a, axis, out, keepdims, False, False)


def argmax(a, axis=None, out=None, *, keepdims=False):
    return _arg(a, axis, out, keepdims, True, False)


def count_nonzero(a, axis=None, *, keepdims=False):
    a = asarray(a)
    if a.dtype.kind == "V":
        from ._selection import _values

        mask = ndarray(a.shape, bool)

        def truth(value, t):
            if t.subdtype:
                return builtins.any(truth(x, t.base) for x in value)
            if t.names is not None:
                return builtins.any(
                    truth(x, field) for x, (field, _) in zip(value, t._field_layout())
                )
            if t.kind == "V":
                return builtins.any(value)
            return bool(value)

        for i, value in enumerate(_values(a)):
            mask._storage[i] = truth(value, a.dtype)
    else:
        mask = asarray(a, bool)
    return sum(mask, axis, dtype=int, keepdims=keepdims)


def _cum(f, a, axis, dtype, out, initial, flatten):
    source = a
    a = asarray(a)
    if axis is None:
        if not flatten and a.ndim != 1:
            raise ValueError("axis required for this input")
        a = a.ravel()
        axis = 0
    if not initial:
        result = f.accumulate(a, axis, dtype, out)
        return (
            source.__array_wrap__(result)
            if out is None and isinstance(source, ndarray)
            else result
        )
    x = f.accumulate(a, axis, dtype)
    axis = normalize_axis_index(axis, a.ndim)
    shape = list(a.shape)
    shape[axis] += 1
    result = ndarray(shape, x.dtype)
    key = (slice(None),) * axis
    result[key + (0,)] = f.identity
    result[key + (slice(1, None),)] = x
    return _finish_reduction(source, result, axis, output_tuple(out, 1)[0])


def cumsum(a, axis=None, dtype=None, out=None):
    return _cum(ops.add, a, axis, dtype, out, False, True)


def cumprod(a, axis=None, dtype=None, out=None):
    return _cum(ops.multiply, a, axis, dtype, out, False, True)


def cumulative_sum(x, /, *, axis=None, dtype=None, out=None, include_initial=False):
    return _cum(ops.add, x, axis, dtype, out, include_initial, False)


def cumulative_prod(x, /, *, axis=None, dtype=None, out=None, include_initial=False):
    return _cum(ops.multiply, x, axis, dtype, out, include_initial, False)


def _without_nan(a, replacement):
    source = a
    a = asarray(a)
    if a.dtype.kind not in "fc":
        return source if isinstance(source, ndarray) else a
    a = a.copy()
    for i, x in enumerate(a.flat):
        if x != x:
            a._storage[i] = replacement
    return source.__array_wrap__(a) if isinstance(source, ndarray) else a


def nansum(
    a, axis=None, dtype=None, out=None, keepdims=False, initial=_MISSING, where=True
):
    return sum(_without_nan(a, 0), axis, dtype, out, keepdims, initial, where)


def nanprod(
    a, axis=None, dtype=None, out=None, keepdims=False, initial=_MISSING, where=True
):
    return prod(_without_nan(a, 1), axis, dtype, out, keepdims, initial, where)


def nancumsum(a, axis=None, dtype=None, out=None):
    return cumsum(_without_nan(a, 0), axis, dtype, out)


def nancumprod(a, axis=None, dtype=None, out=None):
    return cumprod(_without_nan(a, 1), axis, dtype, out)


def _contains_nan(result):
    # Object arrays do not have an isnan loop. Match _replace_nan's
    # comparison rule without copying or filling the reduction output.
    if isinstance(result, ndarray) and result.dtype.kind == "O":
        return any(ops.not_equal(result, result, dtype=bool))
    return any(ops.isnan(result))


def _object_nan_extreme(a, axis, out, keepdims, initial, where, op):
    # The object minimum and maximum loops use Python comparisons. A NaN
    # must be removed before comparing, including when it is the last item.
    axes = _axes(a, axis)
    result = ndarray(_shape(a, axes, keepdims), object)
    warned = False
    if where is not True and (initial is _MISSING or initial is None):
        raise ValueError(
            "a reduction without an identity requires initial when using where"
        )
    for i, group in enumerate(_groups(a, axes, where)):
        value = initial if initial is not None else _MISSING
        seen = False
        for x in group:
            seen = True
            if x == x:
                value = x if value is _MISSING else op(value, x)
        if value is _MISSING:
            if not seen:
                raise ValueError(
                    "zero-size array to reduction operation which has no identity"
                )
            value = nan
            warned = True
        result._storage[i] = value
    if warned:
        warnings.warn("All-NaN slice encountered", RuntimeWarning, stacklevel=3)
    return _finish_reduction(a, result, axis, output_tuple(out, 1)[0])


def nanmin(a, axis=None, out=None, keepdims=False, initial=_MISSING, where=True):
    if isinstance(a, ndarray) and a.dtype.kind == "O":
        return _object_nan_extreme(a, axis, out, keepdims, initial, where, builtins.min)
    result = ops.fmin.reduce(
        a, axis, out=out, keepdims=keepdims, initial=initial, where=where
    )
    if _contains_nan(result):
        warnings.warn("All-NaN slice encountered", RuntimeWarning, stacklevel=2)
    return result


def nanmax(a, axis=None, out=None, keepdims=False, initial=_MISSING, where=True):
    if isinstance(a, ndarray) and a.dtype.kind == "O":
        return _object_nan_extreme(a, axis, out, keepdims, initial, where, builtins.max)
    result = ops.fmax.reduce(
        a, axis, out=out, keepdims=keepdims, initial=initial, where=where
    )
    if _contains_nan(result):
        warnings.warn("All-NaN slice encountered", RuntimeWarning, stacklevel=2)
    return result


def nanargmin(a, axis=None, out=None, *, keepdims=False):
    return _arg(a, axis, out, keepdims, False, True)


def nanargmax(a, axis=None, out=None, *, keepdims=False):
    return _arg(a, axis, out, keepdims, True, True)


def nanmean(a, axis=None, dtype=None, out=None, keepdims=False, *, where=True):
    return _stats(a, axis, dtype, out, keepdims, where, "mean", skip_nan=True)


def nanvar(
    a,
    axis=None,
    dtype=None,
    out=None,
    ddof=0,
    keepdims=False,
    *,
    where=True,
    mean=None,
    correction=None,
):
    return _stats(
        a, axis, dtype, out, keepdims, where, "var", _ddof(ddof, correction), True, mean
    )


def nanstd(
    a,
    axis=None,
    dtype=None,
    out=None,
    ddof=0,
    keepdims=False,
    *,
    where=True,
    mean=None,
    correction=None,
):
    return _stats(
        a, axis, dtype, out, keepdims, where, "std", _ddof(ddof, correction), True, mean
    )


def _median(a, axis, out, keepdims, skip_nan, *, warn_empty=True):
    from ._sorting import _permutation, order_key
    from ._time import NAT

    source = a
    a = asarray(a)
    key = order_key(a.dtype)
    axes = _axes(a, axis)
    result = ndarray(
        _shape(a, axes, keepdims), float if a.dtype.kind in "biu" else a.dtype
    )
    if warn_empty and not a.size and result.size:
        warnings.warn("Mean of empty slice", RuntimeWarning, stacklevel=3)
    for j, group in enumerate(_groups(a, axes, True)):
        numbers = []
        for x in group:
            if x != x or (a.dtype.kind in "mM" and x == NAT):
                if skip_nan:
                    continue
                numbers = [nan]
                break
            numbers.append(x)
        n = len(numbers)
        if warn_empty and not n and a.size and skip_nan:
            warnings.warn("All-NaN slice encountered", RuntimeWarning, stacklevel=3)
        if n:
            lo, hi = (n - 1) // 2, n // 2
            indices = _permutation([key(x) for x in numbers], "select", [lo, hi])
            value = (numbers[indices[lo]] + numbers[indices[hi]]) / 2
        else:
            value = nan
        result._storage[j] = result.dtype.convert(value, casting=True)
    return _finish_reduction(source, result, axis, output_tuple(out, 1)[0])


def median(a, axis=None, out=None, overwrite_input=False, keepdims=False):
    from ._statistics import _ureduce, _median as select_median

    return _ureduce(
        a,
        func=select_median,
        keepdims=keepdims,
        axis=axis,
        out=out,
        overwrite_input=overwrite_input,
    )


def nanmedian(a, axis=None, out=None, overwrite_input=False, keepdims=False):
    return _median(a, axis, out, keepdims, True)


def average(a, axis=None, weights=None, returned=False, *, keepdims=_NoValue):

    from ._statistics import _weights_are_valid

    a = np.asanyarray(a)

    if axis is not None:
        axis = normalize_axis_tuple(axis, a.ndim, argname="axis")

    if keepdims is _NoValue:
        # Don't pass on the keepdims argument if one wasn't given.
        keepdims_kw = {}
    else:
        keepdims_kw = {"keepdims": keepdims}

    if weights is None:
        avg = a.mean(axis, **keepdims_kw)
        avg_as_array = np.asanyarray(avg)
        scl = avg_as_array.dtype.type(a.size / avg_as_array.size)
    else:
        wgt = _weights_are_valid(weights=weights, a=a, axis=axis)

        if issubclass(a.dtype.type, (np.integer, np.bool)):
            result_dtype = np.result_type(a.dtype, wgt.dtype, "f8")
        else:
            result_dtype = np.result_type(a.dtype, wgt.dtype)

        scl = wgt.sum(axis=axis, dtype=result_dtype, **keepdims_kw)
        if np.any(scl == 0.0):
            raise ZeroDivisionError("Weights sum to zero, can't be normalized")

        avg = avg_as_array = (
            np.multiply(a, wgt, dtype=result_dtype).sum(axis, **keepdims_kw) / scl
        )

    if returned:
        if scl.shape != avg_as_array.shape:
            scl = np.broadcast_to(scl, avg_as_array.shape, subok=True).copy()
        return avg, scl
    else:
        return avg


# NumPy 2.4.4, numpy/lib/_nanfunctions_impl.py. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
import sys

np = sys.modules[__package__]


def _nan_mask(a, out=None):
    """
    Parameters
    ----------
    a : array-like
        Input array with at least 1 dimension.
    out : ndarray, optional
        Alternate output array in which to place the result.  The default
        is ``None``; if provided, it must have the same shape as the
        expected output and will prevent the allocation of a new array.

    Returns
    -------
    y : bool ndarray or True
        A bool array where ``np.nan`` positions are marked with ``False``
        and other positions are marked with ``True``. If the type of ``a``
        is such that it can't possibly contain ``np.nan``, returns ``True``.
    """
    # we assume that a is an array for this private function

    if a.dtype.kind not in "fc":
        return True

    y = np.isnan(a, out=out)
    y = np.invert(y, out=y)
    return y


def _replace_nan(a, val):
    """
    If `a` is of inexact type, make a copy of `a`, replace NaNs with
    the `val` value, and return the copy together with a boolean mask
    marking the locations where NaNs were present. If `a` is not of
    inexact type, do nothing and return `a` together with a mask of None.

    Note that scalars will end up as array scalars, which is important
    for using the result as the value of the out argument in some
    operations.

    Parameters
    ----------
    a : array-like
        Input array.
    val : float
        NaN values are set to val before doing the operation.

    Returns
    -------
    y : ndarray
        If `a` is of inexact type, return a copy of `a` with the NaNs
        replaced by the fill value, otherwise return `a`.
    mask: {bool, None}
        If `a` is of inexact type, return a boolean mask marking locations of
        NaNs, otherwise return None.

    """
    a = np.asanyarray(a)

    if a.dtype == np.object_:
        # object arrays do not support `isnan` (gh-9009), so make a guess
        mask = np.not_equal(a, a, dtype=bool)
    elif issubclass(a.dtype.type, np.inexact):
        mask = np.isnan(a)
    else:
        mask = None

    if mask is not None:
        a = np.array(a, subok=True, copy=True)
        np.copyto(a, val, where=mask)

    return a, mask
