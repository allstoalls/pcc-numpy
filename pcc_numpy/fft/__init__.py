# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause


from .._array import arange, zeros


# numpy/fft/_helper.py
def fftfreq(n, d=1.0, device=None):
    """Return the Discrete Fourier Transform sample frequencies."""
    if device not in (None, "cpu"):
        raise ValueError("only the cpu device is available")
    if not isinstance(n, int):
        raise ValueError("n should be an integer")
    val = 1.0 / (n * d)
    results = zeros(n, int)
    N = (n - 1) // 2 + 1
    p1 = arange(0, N, dtype=int)
    results[:N] = p1
    p2 = arange(-(n // 2), 0, dtype=int)
    results[N:] = p2
    return results * val


def rfftfreq(n, d=1.0, device=None):
    """Return the Discrete Fourier Transform sample frequencies (for usage with rfft, irfft)."""
    if device not in (None, "cpu"):
        raise ValueError("only the cpu device is available")
    if not isinstance(n, int):
        raise ValueError("n should be an integer")
    val = 1.0 / (n * d)
    N = n // 2 + 1
    results = arange(0, N, dtype=int)
    return results * val


import operator
import warnings
from .. import asarray, conjugate, take, roll, integer, ndarray, dtype, can_cast
from .._axes import normalize_axis_index
from .._elementary import sincos, pi, sqrt
from .._indexing import ndindex

integer_types = (int, integer)
_SWAP_DIRECTION_MAP = {
    None: "forward",
    "forward": "backward",
    "backward": "forward",
    "ortho": "ortho",
}


def _phase(k, n):
    sn, cs = sincos(2 * pi * (k % n) / n)
    return complex(cs, sn)


def _transform(x, sign, cache):
    """Mixed radix decimation in time, switching to a chirp for large primes."""
    n = len(x)
    if n <= 1:
        return x
    if n == 2:
        return [x[0] + x[1], x[0] - x[1]]
    p = 2
    while p * p <= n and n % p:
        p += 1
    if n % p:
        p = n
    if p == n and n > 23:
        m = 1 << (2 * n - 2).bit_length()
        w = [_phase(sign * k * k, 2 * n) for k in range(n)]
        a = _transform([v * c for v, c in zip(x, w)] + [0j] * (m - n), -1, cache)
        z = [v.conjugate() for v in w]
        b = _transform(z + [0j] * (m - 2 * n + 1) + z[:0:-1], -1, cache)
        y = _transform([r * s for r, s in zip(a, b)], 1, cache)
        return [y[k] * w[k] / m for k in range(n)]
    m = n // p
    if (n, sign) not in cache:
        cache[n, sign] = [_phase(sign * k, n) for k in range(n)]
    roots = cache[n, sign]
    parts = [_transform(x[j::p], sign, cache) for j in range(p)]
    return [
        sum(part[k % m] * roots[j * k % n] for j, part in enumerate(parts))
        for k in range(n)
    ]


def _raw_fft(a, n, axis, is_real, is_forward, norm, out=None):
    n = operator.index(n)
    if n <= 0:
        raise ValueError("transform length must be positive")
    axis = normalize_axis_index(axis, a.ndim)
    if norm not in (None, "backward", "forward", "ortho"):
        raise ValueError("invalid normalization")
    if is_real and is_forward and a.dtype.kind == "c":
        raise TypeError("rfft expects real input")
    half = n // 2 + 1
    size = half if is_real and is_forward else n
    width = a.dtype.component.itemsize if a.dtype.kind in "fc" else 8
    dt = dtype(
        "f" + str(width) if is_real and not is_forward else "c" + str(max(8, width * 2))
    )
    shape = a.shape[:axis] + (size,) + a.shape[axis + 1 :]
    if out is not None:
        if out.shape != shape:
            raise ValueError("wrong output shape")
        if not can_cast(dt, out.dtype, "same_kind"):
            raise TypeError("incompatible FFT output dtype")
    result = ndarray(shape, dt)
    factor = (
        1 / sqrt(n)
        if norm == "ortho"
        else 1 / n
        if (norm == "forward") == is_forward
        else 1
    )
    cache = {}
    for ij in ndindex(shape[:axis] + shape[axis + 1 :]):
        key = ij[:axis] + (slice(None),) + ij[axis:]
        count = half if is_real and not is_forward else n
        data = [complex(v) for v in a[key].tolist()[:count]]
        data.extend([0j] * (count - len(data)))
        if count != n:
            data.extend(data[k].conjugate() for k in range(n - count, 0, -1))
        y = _transform(data, -1 if is_forward else 1, cache)
        result[key] = [(v.real if dt.kind == "f" else v) * factor for v in y[:size]]
    if out is None:
        return result
    out[...] = result
    return out


# numpy/fft/_helper.py
def fftshift(x, axes=None):
    """Shift the zero-frequency component to the center of the spectrum."""
    x = asarray(x)
    if axes is None:
        axes = tuple(range(x.ndim))
        shift = [dim // 2 for dim in x.shape]
    elif isinstance(axes, integer_types):
        shift = x.shape[axes] // 2
    else:
        shift = [x.shape[ax] // 2 for ax in axes]
    return roll(x, shift, axes)


def ifftshift(x, axes=None):
    """Undo the frequency shift."""
    x = asarray(x)
    if axes is None:
        axes = tuple(range(x.ndim))
        shift = [-(dim // 2) for dim in x.shape]
    elif isinstance(axes, integer_types):
        shift = -(x.shape[axes] // 2)
    else:
        shift = [-(x.shape[ax] // 2) for ax in axes]
    return roll(x, shift, axes)


# numpy/fft/_pocketfft.py
def _swap_direction(norm):
    try:
        return _SWAP_DIRECTION_MAP[norm]
    except KeyError:
        raise ValueError(
            f'Invalid norm value {norm}; should be "backward", "ortho" or "forward".'
        ) from None


def fft(a, n=None, axis=-1, norm=None, out=None):
    """Compute the one-dimensional discrete Fourier Transform."""
    a = asarray(a)
    if n is None:
        n = a.shape[axis]
    output = _raw_fft(a, n, axis, False, True, norm, out)
    return output


def ifft(a, n=None, axis=-1, norm=None, out=None):
    """Compute the one-dimensional inverse discrete Fourier Transform."""
    a = asarray(a)
    if n is None:
        n = a.shape[axis]
    output = _raw_fft(a, n, axis, False, False, norm, out=out)
    return output


def rfft(a, n=None, axis=-1, norm=None, out=None):
    """Compute the one-dimensional discrete Fourier Transform for real input."""
    a = asarray(a)
    if n is None:
        n = a.shape[axis]
    output = _raw_fft(a, n, axis, True, True, norm, out=out)
    return output


def irfft(a, n=None, axis=-1, norm=None, out=None):
    """Computes the inverse of `rfft`."""
    a = asarray(a)
    if n is None:
        n = (a.shape[axis] - 1) * 2
    output = _raw_fft(a, n, axis, True, False, norm, out=out)
    return output


def hfft(a, n=None, axis=-1, norm=None, out=None):
    """Transform a Hermitian signal into a real spectrum."""
    a = asarray(a)
    if n is None:
        n = (a.shape[axis] - 1) * 2
    new_norm = _swap_direction(norm)
    output = irfft(conjugate(a), n, axis, norm=new_norm, out=None)
    return output


def ihfft(a, n=None, axis=-1, norm=None, out=None):
    """Compute the inverse FFT of a signal that has Hermitian symmetry."""
    a = asarray(a)
    if n is None:
        n = a.shape[axis]
    new_norm = _swap_direction(norm)
    out = rfft(a, n, axis, norm=new_norm, out=out)
    return conjugate(out, out=out)


def _cook_nd_args(a, s=None, axes=None, invreal=0):
    if s is None:
        shapeless = True
        if axes is None:
            s = list(a.shape)
        else:
            s = take(a.shape, axes)
    else:
        shapeless = False
    s = list(s)
    if axes is None:
        if not shapeless:
            msg = "`axes` should not be `None` if `s` is not `None` (Deprecated in NumPy 2.0). In a future version of NumPy, this will raise an error and `s[i]` will correspond to the size along the transformed axis specified by `axes[i]`. To retain current behaviour, pass a sequence [0, ..., k-1] to `axes` for an array of dimension k."
            warnings.warn(msg, DeprecationWarning, stacklevel=3)
        axes = list(range(-len(s), 0))
    if len(s) != len(axes):
        raise ValueError("Shape and axes have different lengths.")
    if invreal and shapeless:
        s[-1] = (a.shape[axes[-1]] - 1) * 2
    if None in s:
        msg = "Passing an array containing `None` values to `s` is deprecated in NumPy 2.0 and will raise an error in a future version of NumPy. To use the default behaviour of the corresponding 1-D transform, pass the value matching the default for its `n` parameter. To use the default behaviour for every axis, the `s` argument can be omitted."
        warnings.warn(msg, DeprecationWarning, stacklevel=3)
    s = [a.shape[_a] if _s == -1 else _s for _s, _a in zip(s, axes)]
    return (s, axes)


def _raw_fftnd(a, s=None, axes=None, function=fft, norm=None, out=None):
    a = asarray(a)
    s, axes = _cook_nd_args(a, s, axes)
    itl = list(range(len(axes)))
    itl.reverse()
    for ii in itl:
        a = function(a, n=s[ii], axis=axes[ii], norm=norm, out=out)
    return a


def fftn(a, s=None, axes=None, norm=None, out=None):
    """Compute the N-dimensional discrete Fourier Transform."""
    return _raw_fftnd(a, s, axes, fft, norm, out=out)


def ifftn(a, s=None, axes=None, norm=None, out=None):
    """Compute the N-dimensional inverse discrete Fourier Transform."""
    return _raw_fftnd(a, s, axes, ifft, norm, out=out)


def fft2(a, s=None, axes=(-2, -1), norm=None, out=None):
    """Compute the 2-dimensional discrete Fourier Transform."""
    return _raw_fftnd(a, s, axes, fft, norm, out=out)


def ifft2(a, s=None, axes=(-2, -1), norm=None, out=None):
    """Compute the 2-dimensional inverse discrete Fourier Transform."""
    return _raw_fftnd(a, s, axes, ifft, norm, out=None)


def rfftn(a, s=None, axes=None, norm=None, out=None):
    """Compute the N-dimensional discrete Fourier Transform for real input."""
    a = asarray(a)
    s, axes = _cook_nd_args(a, s, axes)
    a = rfft(a, s[-1], axes[-1], norm, out=out)
    for ii in range(len(axes) - 2, -1, -1):
        a = fft(a, s[ii], axes[ii], norm, out=out)
    return a


def rfft2(a, s=None, axes=(-2, -1), norm=None, out=None):
    """Compute the 2-dimensional FFT of a real array."""
    return rfftn(a, s, axes, norm, out=out)


def irfftn(a, s=None, axes=None, norm=None, out=None):
    """Computes the inverse of `rfftn`."""
    a = asarray(a)
    s, axes = _cook_nd_args(a, s, axes, invreal=1)
    for ii in range(len(axes) - 1):
        a = ifft(a, s[ii], axes[ii], norm)
    a = irfft(a, s[-1], axes[-1], norm, out=out)
    return a


def irfft2(a, s=None, axes=(-2, -1), norm=None, out=None):
    """Computes the inverse of `rfft2`."""
    return irfftn(a, s, axes, norm, out=None)


__all__ = "fftfreq rfftfreq fftshift ifftshift fft ifft rfft irfft hfft ihfft fftn ifftn fft2 ifft2 rfftn rfft2 irfftn irfft2".split()


# NumPy 2.4.4 array-function protocol exports.
from .._dispatch import install as _install_dispatch

_install_dispatch(
    globals(),
    [
        "fft",
        "fft2",
        "fftn",
        "fftshift",
        "hfft",
        "ifft",
        "ifft2",
        "ifftn",
        "ifftshift",
        "ihfft",
        "irfft",
        "irfft2",
        "irfftn",
        "rfft",
        "rfft2",
        "rfftn",
    ],
)
