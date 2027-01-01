"""Ziggurat samplers for the streams in NumPy 2.4.4 random/src/distributions.

See licenses/NUMPY-RANDOM.txt. Width-specific tables contain numerical data.
"""

from ._elementary import exp, log1p
from ._storage import rounded
from . import _ziggurat as z


def _single(x):
    return rounded(x, 4)


def _tables(k, w, f):
    return k, tuple(map(_single, w)), tuple(map(_single, f))


_NORMAL32 = _tables(z.ki_float, z.wi_float, z.fi_float)
_EXP32 = _tables(z.ke_float, z.we_float, z.fe_float)
_NORMAL64 = z.ki_double, z.wi_double, z.fi_double
_EXP64 = z.ke_double, z.we_double, z.fe_double


def draw(bitgen, normal, single=False):
    """Take a fast rectangular sample and reject or resample tails."""
    if single:
        k, w, f = _NORMAL32 if normal else _EXP32
        next_word = bitgen._u32

        def unit():
            return (next_word() >> 8) * 2.0**-24

        cast = _single
    else:
        k, w, f = _NORMAL64 if normal else _EXP64
        next_word = bitgen._next_uint64
        unit = bitgen._double
        cast = float
    while True:
        word = next_word()
        if normal:
            mag = (word >> 9) & ((1 << (23 if single else 52)) - 1)
            i = word & 255
            x = cast(mag * w[i])
            if word & 256:
                x = -x
        else:
            word >>= 1 if single else 3
            i = word & 255
            mag = word >> 8
            x = cast(mag * w[i])
        if mag < k[i]:
            return x
        if i == 0:
            if not normal:
                return cast(cast(7.69711747013105) - cast(log1p(-unit())))
            while True:
                dx = cast(-cast(0.2736612373297583) * cast(log1p(-unit())))
                y = -cast(log1p(-unit()))
                if 2 * y > cast(dx * dx):
                    tail = cast(cast(3.654152885361009) + dx)
                    return -tail if mag & 256 else tail
        if (f[i - 1] - f[i]) * unit() + f[i] < exp(-0.5 * x * x if normal else -x):
            return x
