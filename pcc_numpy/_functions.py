# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import collections.abc
import itertools
import operator
import sys
import warnings
from ._array import (
    arange,
    array,
    asarray,
    empty_like,
    isscalar,
    ndarray,
    ones,
    zeros_like,
)
from ._axes import normalize_axis_index, normalize_axis_tuple
from ._construction import asanyarray
from ._dtype import result_type
from ._elementary import pi
from ._iteration import broadcast, _parse_gufunc_signature as _parse_gufunc_signature
from ._join import concatenate
from ._manipulation import ravel
from ._math_extra import typecodes
from ._ops import (
    add,
    arctan2,
    cos,
    exp,
    less_equal,
    mod,
    not_equal,
    sin,
    sqrt,
    subtract,
)
from ._selection import where
from ._stack import vstack

from .lib import add_newdoc as add_newdoc

np = sys.modules[__package__]
_MISSING = object()


def linspace(
    start,
    stop,
    num=50,
    endpoint=True,
    retstep=False,
    dtype=None,
    axis=0,
    *,
    device=None,
):
    if device not in (None, "cpu"):
        raise ValueError("only cpu is supported")
    num = operator.index(num)
    if num < 0:
        raise ValueError("number of samples must be nonnegative")
    dt = result_type(
        start if isinstance(start, (int, float, complex)) else asarray(start),
        stop if isinstance(stop, (int, float, complex)) else asarray(stop),
        1.0,
    )
    a, b = np.broadcast_arrays(asarray(start, dt), asarray(stop, dt))
    delta = b - a
    divisor = num - 1 if endpoint else num
    step = delta / divisor if divisor > 0 else np.nan
    y = arange(num, dtype=dt).reshape((num,) + (1,) * a.ndim)
    if divisor > 0:
        y = (y / divisor) * delta if np.any(step == 0) else y * step
    else:
        y = y * delta
    y = y + a
    if endpoint and num > 1:
        y[-1] = b
    if axis != 0:
        y = np.moveaxis(y, 0, axis)
    if dtype is not None:
        if np.dtype(dtype).kind in "iu":
            y = np.floor(y)
        y = y.astype(dtype, copy=False)
    owners = [
        x
        for x in (start, stop)
        if isinstance(x, np.ndarray)
        and type(x) is not np.ndarray
        and type(x).__getitem__ is np.ndarray.__getitem__
    ]
    if owners:
        y = max(
            owners, key=lambda x: getattr(x, "__array_priority__", 0)
        ).__array_wrap__(y)
    return (y, step) if retstep else y


def ediff1d(ary, to_end=None, to_begin=None):
    a = asarray(ary).ravel()
    result = diff(a)
    parts = [result]
    for value, front in ((to_begin, True), (to_end, False)):
        if value is None:
            continue
        x = asarray(value)
        if not np.can_cast(x, a.dtype, casting="same_kind"):
            name = "to_begin" if front else "to_end"
            raise TypeError(
                f"dtype of `{name}` must be compatible with input `ary` under the `same_kind` rule"
            )
        parts.insert(0 if front else len(parts), x.astype(a.dtype).ravel())
    values = concatenate(parts)
    return ary.__array_wrap__(values) if isinstance(ary, np.ndarray) else values


def interp(x, xp, fp, left=None, right=None, period=None):
    x = asarray(x, float)
    xp = asarray(xp, float)
    dt = complex if np.iscomplexobj(fp) else float
    fp = asarray(fp, dt)
    if xp.ndim != 1 or fp.ndim != 1 or xp.size != fp.size or not xp.size:
        raise ValueError(
            "xp and fp must be nonempty one-dimensional arrays of equal length"
        )
    if period is not None:
        if period == 0:
            raise ValueError("period must be nonzero")
        period = abs(period)
        x = asarray(x % period)
        xp = xp % period
        order = xp.argsort()
        xp, fp = xp[order], fp[order]
        xp = concatenate((xp[-1:] - period, xp, xp[:1] + period))
        fp = concatenate((fp[-1:], fp, fp[:1]))
        left = right = None
    xs, ys = xp.tolist(), fp.tolist()
    lo = ys[0] if left is None else dt(left)
    hi = ys[-1] if right is None else dt(right)
    result = ndarray(x.shape, dt)

    def interpolate(t, x0, x1, y0, y1):
        # Re-evaluate from the opposite endpoint if an infinite operand
        # produced NaN. Treat real and imaginary components independently.
        slope = (y1 - y0) / (x1 - x0)
        value = y0 + slope * (t - x0)
        if value != value:
            value = y1 + slope * (t - x1)
            if value != value and y0 == y1:
                value = y0
        return value

    for i, t in enumerate(np._selection._values(x)):
        if t != t:
            v = t
        elif t < xs[0]:
            v = lo
        elif t > xs[-1]:
            v = hi
        else:
            a, b = 0, len(xs)
            while a + 1 < b:
                m = (a + b) // 2
                if xs[m] <= t:
                    a = m
                else:
                    b = m
            if xs[a] == t or b == len(xs):
                v = ys[a]
            else:
                v = interpolate(t, xs[a], xs[b], ys[a].real, ys[b].real)
                if dt is complex:
                    v = complex(v, interpolate(t, xs[a], xs[b], ys[a].imag, ys[b].imag))
        result._storage[i] = v
    return result[()]


def cross(a, b, axisa=-1, axisb=-1, axisc=-1, axis=None):
    if axis is not None:
        axisa = axisb = axisc = axis
    if not np.ndim(a) or not np.ndim(b):
        raise ValueError("At least one array has zero dimension")
    a, b = np.moveaxis(a, axisa, -1), np.moveaxis(b, axisb, -1)
    if a.shape[-1] not in (2, 3) or b.shape[-1] not in (2, 3):
        raise ValueError("incompatible dimensions for cross product")
    x, y = a[..., 0], a[..., 1]
    u, v = b[..., 0], b[..., 1]
    z = x * v - y * u
    if a.shape[-1] == b.shape[-1] == 2:
        return asarray(z)
    w = a[..., 2] if a.shape[-1] == 3 else 0
    t = b[..., 2] if b.shape[-1] == 3 else 0
    return np.stack((y * t - w * v, w * u - x * t, z), axis=axisc)


def _signal(a, v, mode, correlation):
    a, v = asarray(a), asarray(v)
    if not a.size or not v.size:
        raise ValueError("a cannot be empty" if not a.size else "v cannot be empty")
    if a.ndim != 1 or v.ndim != 1:
        raise ValueError("expected two nonempty vectors")
    if not isinstance(mode, str):
        code = operator.index(mode)
        if code not in (0, 1, 2):
            raise ValueError("invalid mode")
        mode = ("valid", "same", "full")[code]
    dt = result_type(a, v)
    if dt.kind not in "biufcO":
        raise TypeError("unsupported signal dtype")
    x = a.astype(dt, copy=False).tolist()
    kernel = v.astype(dt, copy=False).tolist()
    if correlation:
        kernel.reverse()
        if dt.kind == "c":
            kernel = [z.conjugate() for z in kernel]
    n, m = len(x), len(kernel)
    if mode == "full":
        start, count = 0, n + m - 1
    elif mode == "same":
        count = max(n, m)
        start = n // 2 if correlation and m > n else (min(n, m) - 1) // 2
    elif mode == "valid":
        start, count = min(n, m) - 1, abs(n - m) + 1
    else:
        raise ValueError("mode must be full, same or valid")
    out = ndarray(count, dt)
    for i in range(start, start + count):
        total = 0
        for j in range(max(0, i - m + 1), min(n, i + 1)):
            total += x[j] * kernel[i - j]
        out._storage[i - start] = dt.convert(total, casting=True)
    return out


def convolve(a, v, mode="full"):
    return _signal(a, v, mode, False)


def correlate(a, v, mode="valid"):
    return _signal(a, v, mode, True)


def vander(x, N=None, increasing=False):
    a = asarray(x)
    if a.ndim != 1:
        raise ValueError("x must be one-dimensional")
    n = a.size if N is None else operator.index(N)
    dt = result_type(a, int)
    out = ndarray((a.size, n), dt)
    for i, value in enumerate(a.tolist()):
        p = 1
        for j in range(n):
            out._storage[i * n + (j if increasing else n - 1 - j)] = p
            p = dt.convert(p * value, casting=True)
    return out


_i0A = [
    -4.4153416464793395e-18,
    3.3307945188222384e-17,
    -2.431279846547955e-16,
    1.715391285555133e-15,
    -1.1685332877993451e-14,
    7.676185498604936e-14,
    -4.856446783111929e-13,
    2.95505266312964e-12,
    -1.726826291441556e-11,
    9.675809035373237e-11,
    -5.189795601635263e-10,
    2.6598237246823866e-09,
    -1.300025009986248e-08,
    6.046995022541919e-08,
    -2.670793853940612e-07,
    1.1173875391201037e-06,
    -4.4167383584587505e-06,
    1.6448448070728896e-05,
    -5.754195010082104e-05,
    0.00018850288509584165,
    -0.0005763755745385824,
    0.0016394756169413357,
    -0.004324309995050576,
    0.010546460394594998,
    -0.02373741480589947,
    0.04930528423967071,
    -0.09490109704804764,
    0.17162090152220877,
    -0.3046826723431984,
    0.6767952744094761,
]
_i0B = [
    -7.233180487874754e-18,
    -4.830504485944182e-18,
    4.46562142029676e-17,
    3.461222867697461e-17,
    -2.8276239805165836e-16,
    -3.425485619677219e-16,
    1.7725601330565263e-15,
    3.8116806693526224e-15,
    -9.554846698828307e-15,
    -4.150569347287222e-14,
    1.54008621752141e-14,
    3.8527783827421426e-13,
    7.180124451383666e-13,
    -1.7941785315068062e-12,
    -1.3215811840447713e-11,
    -3.1499165279632416e-11,
    1.1889147107846439e-11,
    4.94060238822497e-10,
    3.3962320257083865e-09,
    2.266668990498178e-08,
    2.0489185894690638e-07,
    2.8913705208347567e-06,
    6.889758346916825e-05,
    0.0033691164782556943,
    0.8044904110141088,
]


# numpy/lib/_function_base_impl.py
def append(arr, values, axis=None):
    """Append values to the end of an array."""
    arr = asanyarray(arr)
    if axis is None:
        if arr.ndim != 1:
            arr = arr.ravel()
        values = ravel(values)
        axis = arr.ndim - 1
    return concatenate((arr, values), axis=axis)


def angle(z, deg=False):
    """Return the angle of the complex argument."""
    z = asanyarray(z)
    if issubclass(z.dtype.type, np.complexfloating):
        zimag = z.imag
        zreal = z.real
    else:
        zimag = 0
        zreal = z
    a = arctan2(zimag, zreal)
    if deg:
        a *= 180 / pi
    return a


def asarray_chkfinite(a, dtype=None, order=None):
    """Convert the input to an array, checking for NaNs or Infs."""
    a = asarray(a, dtype=dtype, order=order)
    if a.dtype.char in typecodes["AllFloat"] and (not np.isfinite(a).all()):
        raise ValueError("array must not contain infs or NaNs")
    return a


def blackman(M):
    """Return the Blackman window."""
    values = np.array([0.0, M])
    M = values.item(1)
    if M < 1:
        return array([], dtype=values.dtype)
    if M == 1:
        return ones(1, dtype=values.dtype)
    n = arange(1 - M, M, 2)
    return 0.42 + 0.5 * cos(pi * n / (M - 1)) + 0.08 * cos(2.0 * pi * n / (M - 1))


def hanning(M):
    """Return the Hanning window."""
    values = np.array([0.0, M])
    M = values.item(1)
    if M < 1:
        return array([], dtype=values.dtype)
    if M == 1:
        return ones(1, dtype=values.dtype)
    n = arange(1 - M, M, 2)
    return 0.5 + 0.5 * cos(pi * n / (M - 1))


def hamming(M):
    """Return the Hamming window."""
    values = np.array([0.0, M])
    M = values.item(1)
    if M < 1:
        return array([], dtype=values.dtype)
    if M == 1:
        return ones(1, dtype=values.dtype)
    n = arange(1 - M, M, 2)
    return 0.54 + 0.46 * cos(pi * n / (M - 1))


def bartlett(M):
    """Return the Bartlett window."""
    values = np.array([0.0, M])
    M = values.item(1)
    if M < 1:
        return array([], dtype=values.dtype)
    if M == 1:
        return ones(1, dtype=values.dtype)
    n = arange(1 - M, M, 2)
    return where(less_equal(n, 0), 1 + n / (M - 1), 1 - n / (M - 1))


def kaiser(M, beta):
    """Return the Kaiser window."""
    values = np.array([0.0, M, beta])
    M = values[1]
    beta = values[2]
    if M == 1:
        return np.ones(1, dtype=values.dtype)
    n = arange(0, M, dtype=values.dtype)
    alpha = (M - 1) / 2.0
    return i0(beta * sqrt(1 - ((n - alpha) / alpha) ** 2.0)) / i0(beta)


def sinc(x):
    """Return the normalized sinc function."""
    x = np.asanyarray(x)
    x = pi * x
    eps = np.finfo(x.dtype).eps if x.dtype.kind == "f" else 1e-20
    y = where(x, x, eps)
    return sin(y) / y


def piecewise(x, condlist, funclist, *args, **kw):
    """Evaluate a piecewise-defined function."""
    x = asanyarray(x)
    n2 = len(funclist)
    if isscalar(condlist) or (
        not isinstance(condlist[0], (list, ndarray)) and x.ndim != 0
    ):
        condlist = [condlist]
    condlist = asarray(condlist, dtype=bool)
    n = len(condlist)
    if n == n2 - 1:
        condelse = ~np.any(condlist, axis=0, keepdims=True)
        condlist = np.concatenate([condlist, condelse], axis=0)
        n += 1
    elif n != n2:
        raise ValueError(
            f"with {n} condition(s), either {n} or {n + 1} functions are expected"
        )
    y = zeros_like(x)
    for cond, func in zip(condlist, funclist):
        if not isinstance(func, collections.abc.Callable):
            y[cond] = func
        else:
            vals = x[cond]
            if vals.size > 0:
                y[cond] = func(vals, *args, **kw)
    return y


def meshgrid(*xi, copy=True, sparse=False, indexing="xy"):
    """Return a tuple of coordinate matrices from coordinate vectors."""
    ndim = len(xi)
    if indexing not in ["xy", "ij"]:
        raise ValueError("Valid values for `indexing` are 'xy' and 'ij'.")
    s0 = (1,) * ndim
    output = [
        np.asanyarray(x).reshape(s0[:i] + (-1,) + s0[i + 1 :]) for i, x in enumerate(xi)
    ]
    if indexing == "xy" and ndim > 1:
        output[0] = output[0].reshape((1, -1) + s0[2:])
        output[1] = output[1].reshape((-1, 1) + s0[2:])
    if not sparse:
        output = np.broadcast_arrays(*output, subok=True)
    if copy:
        output = tuple((x.copy() for x in output))
    return output


def diff(a, n=1, axis=-1, prepend=_MISSING, append=_MISSING):
    """Calculate the n-th discrete difference along the given axis."""
    if n == 0:
        return a
    if n < 0:
        raise ValueError("order must be non-negative but got " + repr(n))
    a = asanyarray(a)
    nd = a.ndim
    if nd == 0:
        raise ValueError("diff requires input that is at least one dimensional")
    axis = normalize_axis_index(axis, nd)
    combined = []
    if prepend is not _MISSING:
        prepend = np.asanyarray(prepend)
        if prepend.ndim == 0:
            shape = list(a.shape)
            shape[axis] = 1
            prepend = np.broadcast_to(prepend, tuple(shape))
        combined.append(prepend)
    combined.append(a)
    if append is not _MISSING:
        append = np.asanyarray(append)
        if append.ndim == 0:
            shape = list(a.shape)
            shape[axis] = 1
            append = np.broadcast_to(append, tuple(shape))
        combined.append(append)
    if len(combined) > 1:
        a = np.concatenate(combined, axis)
    slice1 = [slice(None)] * nd
    slice2 = [slice(None)] * nd
    slice1[axis] = slice(1, None)
    slice2[axis] = slice(None, -1)
    slice1 = tuple(slice1)
    slice2 = tuple(slice2)
    op = not_equal if a.dtype == np.bool else subtract
    for _ in range(n):
        a = op(a[slice1], a[slice2])
    return a


def gradient(f, *varargs, axis=None, edge_order=1):
    """Return the gradient of an N-dimensional array."""
    f = np.asanyarray(f)
    N = f.ndim
    if axis is None:
        axes = tuple(range(N))
    else:
        axes = normalize_axis_tuple(axis, N)
    len_axes = len(axes)
    n = len(varargs)
    if n == 0:
        dx = [1.0] * len_axes
    elif n == 1 and np.ndim(varargs[0]) == 0:
        dx = varargs * len_axes
    elif n == len_axes:
        dx = list(varargs)
        for i, distances in enumerate(dx):
            distances = np.asanyarray(distances)
            if distances.ndim == 0:
                continue
            elif distances.ndim != 1:
                raise ValueError("distances must be either scalars or 1d")
            if len(distances) != f.shape[axes[i]]:
                raise ValueError(
                    "when 1d, distances must match the length of the corresponding dimension"
                )
            if np.issubdtype(distances.dtype, np.integer):
                distances = distances.astype(np.float64)
            diffx = np.diff(distances)
            if (diffx == diffx[0]).all():
                diffx = diffx[0]
            dx[i] = diffx
    else:
        raise TypeError("invalid number of arguments")
    if edge_order > 2:
        raise ValueError("'edge_order' greater than 2 not supported")
    outvals = []
    slice1 = [slice(None)] * N
    slice2 = [slice(None)] * N
    slice3 = [slice(None)] * N
    slice4 = [slice(None)] * N
    otype = f.dtype
    if otype.type is np.datetime64:
        otype = np.dtype(otype.name.replace("datetime", "timedelta"))
        f = f.view(otype)
    elif otype.type is np.timedelta64:
        pass
    elif np.issubdtype(otype, np.inexact):
        pass
    else:
        if np.issubdtype(otype, np.integer):
            f = f.astype(np.float64)
        otype = np.float64
    for axis, ax_dx in zip(axes, dx):
        if f.shape[axis] < edge_order + 1:
            raise ValueError(
                "Shape of array too small to calculate a numerical gradient, at least (edge_order + 1) elements are required."
            )
        out = np.empty_like(f, dtype=otype)
        uniform_spacing = np.ndim(ax_dx) == 0
        slice1[axis] = slice(1, -1)
        slice2[axis] = slice(None, -2)
        slice3[axis] = slice(1, -1)
        slice4[axis] = slice(2, None)
        if uniform_spacing:
            out[tuple(slice1)] = (f[tuple(slice4)] - f[tuple(slice2)]) / (2.0 * ax_dx)
        else:
            dx1 = ax_dx[0:-1]
            dx2 = ax_dx[1:]
            a = -dx2 / (dx1 * (dx1 + dx2))
            b = (dx2 - dx1) / (dx1 * dx2)
            c = dx1 / (dx2 * (dx1 + dx2))
            shape = np.ones(N, dtype=int)
            shape[axis] = -1
            a = a.reshape(tuple(shape))
            b = b.reshape(tuple(shape))
            c = c.reshape(tuple(shape))
            out[tuple(slice1)] = (
                a * f[tuple(slice2)] + b * f[tuple(slice3)] + c * f[tuple(slice4)]
            )
        if edge_order == 1:
            slice1[axis] = 0
            slice2[axis] = 1
            slice3[axis] = 0
            dx_0 = ax_dx if uniform_spacing else ax_dx[0]
            out[tuple(slice1)] = (f[tuple(slice2)] - f[tuple(slice3)]) / dx_0
            slice1[axis] = -1
            slice2[axis] = -1
            slice3[axis] = -2
            dx_n = ax_dx if uniform_spacing else ax_dx[-1]
            out[tuple(slice1)] = (f[tuple(slice2)] - f[tuple(slice3)]) / dx_n
        else:
            slice1[axis] = 0
            slice2[axis] = 0
            slice3[axis] = 1
            slice4[axis] = 2
            if uniform_spacing:
                a = -1.5 / ax_dx
                b = 2.0 / ax_dx
                c = -0.5 / ax_dx
            else:
                dx1 = ax_dx[0]
                dx2 = ax_dx[1]
                a = -(2.0 * dx1 + dx2) / (dx1 * (dx1 + dx2))
                b = (dx1 + dx2) / (dx1 * dx2)
                c = -dx1 / (dx2 * (dx1 + dx2))
            out[tuple(slice1)] = (
                a * f[tuple(slice2)] + b * f[tuple(slice3)] + c * f[tuple(slice4)]
            )
            slice1[axis] = -1
            slice2[axis] = -3
            slice3[axis] = -2
            slice4[axis] = -1
            if uniform_spacing:
                a = 0.5 / ax_dx
                b = -2.0 / ax_dx
                c = 1.5 / ax_dx
            else:
                dx1 = ax_dx[-2]
                dx2 = ax_dx[-1]
                a = dx2 / (dx1 * (dx1 + dx2))
                b = -(dx2 + dx1) / (dx1 * dx2)
                c = (2.0 * dx2 + dx1) / (dx2 * (dx1 + dx2))
            out[tuple(slice1)] = (
                a * f[tuple(slice2)] + b * f[tuple(slice3)] + c * f[tuple(slice4)]
            )
        outvals.append(out)
        slice1[axis] = slice(None)
        slice2[axis] = slice(None)
        slice3[axis] = slice(None)
        slice4[axis] = slice(None)
    if len_axes == 1:
        return outvals[0]
    return tuple(outvals)


def trapezoid(y, x=None, dx=1.0, axis=-1):
    """Integrate along the given axis using the composite trapezoidal rule."""
    y = asanyarray(y)
    if x is None:
        d = dx
    else:
        x = asanyarray(x)
        if x.ndim == 1:
            d = diff(x)
            shape = [1] * y.ndim
            shape[axis] = d.shape[0]
            d = d.reshape(tuple(shape))
        else:
            d = diff(x, axis=axis)
    nd = y.ndim
    slice1 = [slice(None)] * nd
    slice2 = [slice(None)] * nd
    slice1[axis] = slice(1, None)
    slice2[axis] = slice(None, -1)
    try:
        ret = (d * (y[tuple(slice1)] + y[tuple(slice2)]) / 2.0).sum(axis)
    except ValueError:
        d = np.asarray(d)
        y = np.asarray(y)
        ret = add.reduce(d * (y[tuple(slice1)] + y[tuple(slice2)]) / 2.0, axis)
    return ret


def unwrap(p, discont=None, axis=-1, *, period=2 * pi):
    """Unwrap by taking the complement of large deltas with respect to the period."""
    p = asarray(p)
    nd = p.ndim
    dd = diff(p, axis=axis)
    if discont is None:
        discont = period / 2
    slice1 = [slice(None, None)] * nd
    slice1[axis] = slice(1, None)
    slice1 = tuple(slice1)
    dtype = np.result_type(dd, period)
    if np.issubdtype(dtype, np.integer):
        interval_high, rem = divmod(period, 2)
        boundary_ambiguous = rem == 0
    else:
        interval_high = period / 2
        boundary_ambiguous = True
    interval_low = -interval_high
    ddmod = mod(dd - interval_low, period) + interval_low
    if boundary_ambiguous:
        np.copyto(ddmod, interval_high, where=(ddmod == interval_low) & (dd > 0))
    ph_correct = ddmod - dd
    np.copyto(ph_correct, 0, where=abs(dd) < discont)
    up = array(p, copy=True, dtype=dtype)
    up[slice1] = p[slice1] + ph_correct.cumsum(axis)
    return up


def _arg_trim_zeros(filt):
    """Return indices of the first and last non-zero element."""
    nonzero = np.argwhere(filt) if filt.dtype != np.object_ else np.argwhere(filt != 0)
    if nonzero.size == 0:
        start = stop = np.array([], dtype=np.intp)
    else:
        start = nonzero.min(axis=0)
        stop = nonzero.max(axis=0)
    return (start, stop)


def trim_zeros(filt, trim="fb", axis=None):
    """Remove values along a dimension which are zero along all other."""
    filt_ = np.asarray(filt)
    trim = trim.lower()
    if trim not in {"fb", "bf", "f", "b"}:
        raise ValueError(f"unexpected character(s) in `trim`: {trim!r}")
    if axis is None:
        axis_tuple = tuple(range(filt_.ndim))
    else:
        axis_tuple = normalize_axis_tuple(axis, filt_.ndim, argname="axis")
    if not axis_tuple:
        return filt
    start, stop = _arg_trim_zeros(filt_)
    stop += 1
    if start.size == 0:
        start = stop = np.zeros(filt_.ndim, dtype=np.intp)
    else:
        if "f" not in trim:
            start = (None,) * filt_.ndim
        if "b" not in trim:
            stop = (None,) * filt_.ndim
    sl = tuple(
        (
            slice(start[ax], stop[ax]) if ax in axis_tuple else slice(None)
            for ax in range(filt_.ndim)
        )
    )
    if len(sl) == 1:
        return filt[sl[0]]
    return filt[sl]


def _chbevl(x, vals):
    b0 = vals[0]
    b1 = 0.0
    for i in range(1, len(vals)):
        b2 = b1
        b1 = b0
        b0 = x * b1 - b2 + vals[i]
    return 0.5 * (b0 - b2)


def _i0_1(x):
    return exp(x) * _chbevl(x / 2.0 - 2, _i0A)


def _i0_2(x):
    return exp(x) * _chbevl(32.0 / x - 2.0, _i0B) / sqrt(x)


def i0(x):
    """Modified Bessel function of the first kind, order 0."""
    x = np.asanyarray(x)
    if x.dtype.kind == "c":
        raise TypeError("i0 not supported for complex values")
    if x.dtype.kind != "f":
        x = x.astype(float)
    x = np.abs(x)
    return piecewise(x, [x <= 8.0], [_i0_1, _i0_2])


# numpy/_core/numeric.py
def roll(a, shift, axis=None):
    """Roll array elements along a given axis."""
    a = asanyarray(a)
    if axis is None:
        return roll(a.ravel(), shift, 0).reshape(a.shape)
    else:
        axis = normalize_axis_tuple(axis, a.ndim, allow_duplicate=True)
        broadcasted = broadcast(shift, axis)
        if broadcasted.ndim > 1:
            raise ValueError("'shift' and 'axis' should be scalars or 1D sequences")
        shifts = dict.fromkeys(range(a.ndim), 0)
        for sh, ax in broadcasted:
            shifts[ax] += int(sh)
        rolls = [((slice(None), slice(None)),)] * a.ndim
        for ax, offset in shifts.items():
            offset %= a.shape[ax] or 1
            if offset:
                rolls[ax] = (
                    (slice(None, -offset), slice(offset, None)),
                    (slice(-offset, None), slice(None, offset)),
                )
        result = empty_like(a)
        for indices in itertools.product(*rolls):
            arr_index, res_index = zip(*indices)
            result[res_index] = a[arr_index]
        return result


# numpy/_core/function_base.py
def geomspace(start, stop, num=50, endpoint=True, dtype=None, axis=0):
    """Return numbers spaced evenly on a log scale (a geometric progression)."""
    start = asanyarray(start)
    stop = asanyarray(stop)
    if np.any(start == 0) or np.any(stop == 0):
        raise ValueError("Geometric sequence cannot include zero")
    dt = result_type(start, stop, float(num), np.zeros((), dtype))
    if dtype is None:
        dtype = dt
    else:
        dtype = np.dtype(dtype)
    start = start.astype(dt, copy=True)
    stop = stop.astype(dt, copy=True)
    out_sign = np.sign(start)
    start /= out_sign
    stop = stop / out_sign
    log_start = np.log10(start)
    log_stop = np.log10(stop)
    result = logspace(
        log_start, log_stop, num=num, endpoint=endpoint, base=10.0, dtype=dt
    )
    if num > 0:
        result[0] = start
        if num > 1 and endpoint:
            result[-1] = stop
    result *= out_sign
    if axis != 0:
        result = np.moveaxis(result, 0, axis)
    return result.astype(dtype, copy=False)


def logspace(start, stop, num=50, endpoint=True, base=10.0, dtype=None, axis=0):
    """Return numbers spaced evenly on a log scale."""
    if not isinstance(base, (float, int)) and np.ndim(base):
        ndmax = np.broadcast(start, stop, base).ndim
        start, stop, base = (
            np.array(a, copy=None, subok=True, ndmin=ndmax) for a in (start, stop, base)
        )
        base = np.expand_dims(base, axis=axis)
    y = linspace(start, stop, num=num, endpoint=endpoint, axis=axis)
    if dtype is None:
        return np.power(base, y)
    return np.power(base, y).astype(dtype, copy=False)


# numpy/lib/_shape_base_impl.py
def row_stack(tup, *, dtype=None, casting="same_kind"):
    warnings.warn(
        "`row_stack` alias is deprecated. Use `np.vstack` directly.",
        DeprecationWarning,
        stacklevel=2,
    )
    return vstack(tup, dtype=dtype, casting=casting)


def _lerp(a, b, t, out=None):

    diff_b_a = b - a
    lerp_interpolation = add(a, diff_b_a * t, out=... if out is None else out)
    subtract(
        b,
        diff_b_a * (1 - t),
        out=lerp_interpolation,
        where=t >= 0.5,
        casting="unsafe",
        dtype=type(lerp_interpolation.dtype),
    )
    if lerp_interpolation.ndim == 0 and out is None:
        lerp_interpolation = lerp_interpolation[()]  # unpack 0d arrays
    return lerp_interpolation
