"""Elementary scalar functions using Python arithmetic, independent of libm wrappers."""

from ._storage import float_bits, from_bits
from . import _wide_math

pi = 3.141592653589793
inf = float("inf")
nan = float("nan")
_ln2 = 0.6931471805599453
_ln2_hi = 0.6931471803691238
_ln2_lo = 1.9082149292705877e-10
_ln10 = 2.302585092994046


def signbit(x):
    return x < 0 or (x == 0 or x != x) and bool(float_bits(x, 8) >> 63)


def copysign(x, y):
    return -abs(x) if signbit(y) else abs(x)


def finite(x):
    return x == x and abs(x) != inf


def frexp(x):
    if not x or not finite(x):
        return x, 0
    top, bottom = float(x).as_integer_ratio()
    e = top.bit_length() - bottom.bit_length() + 1
    if e > 0:
        return top / (bottom << e), e
    return (top << -e) / bottom, e


def ldexp(x, e):
    if not x or not finite(x):
        return x
    if e > 2100:
        return copysign(inf, x)
    if e < -2100:
        return copysign(0.0, x)
    while e > 1023:
        x *= 2.0**1023
        e -= 1023
    while e < -1022:
        x *= 2.0**-1022
        e += 1022
    return x * (2.0**e)


def nextafter(x, y, width):
    if x != x or y != y:
        return nan
    if x == y:
        return y
    if not x:
        return copysign(from_bits(1, width), y)
    i = float_bits(x, width)
    return from_bits(i + (1 if (x > 0) == (y > x) else -1), width)


def sqrt(x):
    if x < 0:
        return nan
    if not x or not finite(x):
        return x
    n, d = float(x).as_integer_ratio()
    e = d.bit_length() - 1
    if e % 2:
        n <<= 1
        e += 1
    return _rounded_root(n, e // 2)


def hypot(a, b):
    x, y = abs(a), abs(b)
    if x == inf or y == inf:
        return inf
    if x != x or y != y:
        return nan
    if x < y:
        x, y = y, x
    if not y:
        return x
    if type(x) is not float or type(y) is not float:
        return x * sqrt(1 + (y / x) ** 2)
    # Express both operands as integers with a common power-of-two
    # denominator. Round the root directly to the binary64 grid, even at
    # the transition to subnormal values.
    a, d = x.as_integer_ratio()
    b, e = y.as_integer_ratio()
    scale = max(d, e)
    s = (a * (scale // d)) ** 2 + (b * (scale // e)) ** 2
    return _rounded_root(s, scale.bit_length() - 1)


def _rounded_root(s, bits):
    """Round sqrt(s) / 2**bits once, using an integer midpoint comparison."""
    step = max((s.bit_length() - 1) // 2 - 52, bits - 1074)
    if step < 0:
        s <<= -2 * step
        bits -= step
        step = 0
    root = _wide_math._root(s >> (2 * step))
    midpoint = (2 * root + 1) ** 2 << (2 * step)
    if 4 * s > midpoint or (4 * s == midpoint and root & 1):
        root += 1
    return ldexp(float(root), step - bits)


def expm1(x):
    if x != x or x == 0:
        return x
    if x > 709.782712893384:
        return inf
    if x < -38:
        return -1.0
    k = round(x / _ln2)
    r = (x - k * _ln2_hi) - k * _ln2_lo
    term = 1.0
    for j in range(18, 1, -1):
        term = 1 + r * term / j
    p = r * term
    if k == 0:
        return p
    if k == 1:
        return 1 + 2 * p
    return ldexp(1 + p, k) - 1


def exp(x):
    if x != x or x > 709.782712893384:
        return nan if x != x else inf
    if x < -745.1332191019411:
        return 0.0
    k = round(x / _ln2)
    return ldexp(1 + expm1((x - k * _ln2_hi) - k * _ln2_lo), k)


def _log_series(t):
    term = 0.0
    for i in range(33, 0, -2):
        term = 1 / i + t * t * term
    return 2 * t * term


def log(x):
    if x == 0:
        return -inf
    if x < 0:
        return nan
    if not finite(x):
        return x
    m, e = frexp(x)
    if m < 0.7071067811865476:
        e -= 1
        m *= 2
    return e * _ln2_hi + (_log_series((m - 1) / (m + 1)) + e * _ln2_lo)


def log1p(x):
    if abs(x) < 0.375:
        return _log_series(x / (2 + x))
    return log(1 + x)


def _fixed_half_pi():
    # Extra guard bits keep the remainder accurate for large binary64 angles.
    def series(d):
        power = (1 << 1152) // d
        total = 0
        i = 1
        while power:
            total += power // i if i % 4 == 1 else -(power // i)
            power //= d * d
            i += 2
        return total

    return 8 * series(5) - 2 * series(239)


_HALF_PI_1152 = _fixed_half_pi()


def sincos(x):
    if not finite(x):
        return nan, nan
    if abs(x) <= pi / 4:
        k, r = 0, x
    elif abs(x) < 2**18:
        k = round(x / (pi / 2))
        r = (x - k * 1.5707963267341256) - k * 6.077100506506192e-11
    else:
        half_pi = _HALF_PI_1152
        a, b = float(x).as_integer_ratio()
        numerator = (a << 1152) // b
        k = (numerator + half_pi // 2) // half_pi
        r = (numerator - k * half_pi) / (1 << 1152)
    t = -r * r
    sine = cosine = 1.0
    for j in range(20, 1, -2):
        sine = 1 + t * sine / (j * (j + 1))
        cosine = 1 + t * cosine / (j * (j - 1))
    sine *= r
    return ((sine, cosine), (cosine, -sine), (-sine, -cosine), (-cosine, sine))[k % 4]


def atan(x):
    a = abs(x)
    reciprocal = a > 1
    if reciprocal:
        a = 1 / a
    centered = a > 0.41421356237309503
    if centered:
        a = (a - 1) / (a + 1)
    term = 0.0
    for i in range(47, 0, -2):
        term = 1 / i - a * a * term
    y = a * term
    if centered:
        y += pi / 4
    if reciprocal:
        y = pi / 2 - y
    return copysign(y, x)


def atan2(y, x):
    if x != x or y != y:
        return nan
    if abs(x) == inf and abs(y) == inf:
        a = pi / 4
    elif y == 0:
        a = 0.0
    elif x == 0:
        a = pi / 2
    else:
        a = atan(abs(y / x))
    if signbit(x):
        a = pi - a
    return copysign(a, y)


def _complex_log(z, add_one=False):
    a, b = z.real, z.imag
    x = (1 + a) if add_one else a
    if finite(a) and finite(b):
        real = _wide_math.log_magnitude(a, b, add_one)
    else:
        real = log(hypot(x, b))
    return complex(real, atan2(b, x))


def _inverse_sine(a, b, cosine=False):
    # The average distance to the foci +1 and -1 is cosh(|imag|).
    # Rationalize the two subtractions to retain the small distance
    # corrections and the sign of the lip of each branch cut.
    x, y = abs(a), abs(b)
    if not x:
        imag = _wide_math.hyperbolic("arcsinh", b)
        return complex(pi / 2, -imag) if cosine else complex(a, imag)
    if not y and x <= 1:
        return complex(_wide_math.inverse_sine(a, cosine), -b if cosine else b)
    if x != x or y != y:
        return complex(nan, nan)
    if max(x, y) > 2.0**500:
        imag = copysign(_complex_log(complex(a, b)).real + _ln2, b)
        return complex(atan2(y, a), -imag) if cosine else complex(atan2(a, y), imag)
    u, v = 1 + x, abs(1 - x)
    extra = 0.0
    if y:
        extra = 0.5 * y * (y / (hypot(u, y) + u) + y / (hypot(v, y) + v))
    delta = max(0.0, x - 1) + extra
    near = max(0.0, 1 - x) + extra
    other = sqrt(near) * sqrt(1 + delta + x)
    height = _wide_math.log1p(delta + sqrt(delta) * sqrt(2 + delta))
    if not delta and y and x < 1:
        height = y / sqrt((1 - x) * (1 + x))
    if cosine:
        return complex(atan2(other, a), -copysign(height, b))
    return complex(atan2(a, other), copysign(height, b))


def _inverse_tanh(a, b):
    x, y = abs(a), abs(b)
    if not y and x <= 1:
        return complex(_wide_math.hyperbolic("arctanh", a), b)
    if not x:
        return complex(a, atan(b))
    if max(x, y) > 2.0**500:
        scale = max(x, y)
        real = (
            (x / scale) / ((x / scale) ** 2 + (y / scale) ** 2) / scale
            if finite(scale)
            else 0.0
        )
        return complex(copysign(real, a), copysign(pi / 2, b))
    r = (1 - x) * (1 - x) + y * y
    if r < 2.0**-900:
        real = 0.5 * (_ln2 - _complex_log(complex(1 - x, y)).real)
    else:
        real = 0.25 * _wide_math.log1p(4 * x / r)
    return complex(copysign(real, a), 0.5 * atan2(2 * b, (1 - x) * (1 + x) - y * y))


def _complex_sqrt(z):
    r, i = z.real, z.imag
    if abs(i) == inf:
        return complex(inf, i)
    if r == inf:
        return complex(inf, i if i != i else copysign(0.0, i))
    if r == -inf:
        return complex(nan if i != i else 0.0, copysign(inf, i))
    v = sqrt(0.5 * hypot(r, i) + 0.5 * abs(r))
    w = abs(i) / (2 * v) if v else 0.0
    return complex(v if r >= 0 else w, copysign(w if r >= 0 else v, i))


def complex_unary(name, x):
    a, b = x.real, x.imag
    if name == "sqrt":
        return _complex_sqrt(x)
    if name in ("log", "log1p", "log2", "log10"):
        if name == "log1p":
            return _complex_log(x, True)
        result = _complex_log(x)
        if name == "log":
            return result
        scale = _ln2 if name == "log2" else _ln10
        return complex(result.real / scale, result.imag / scale)
    if name in ("exp", "exp2", "expm1"):
        factor = _ln2 if name == "exp2" else 1
        offset = 1 if name == "expm1" else 0
        if b == 0:
            return complex(expm1(a) if offset else exp(a * factor), b)
        if not finite(b):
            if a == -inf:
                return complex(-offset, copysign(0.0, b))
            # Darwin cexp differs from glibc for a negative infinite phase.
            if a == inf and b == -inf:
                import sys

                if sys.platform == "darwin":
                    return complex(nan, nan)
            return complex(inf if a == inf else nan, nan)
        s, c = sincos(b * factor)
        magnitude = exp(a * factor)
        return complex(c * magnitude - offset, s * magnitude)
    if name in ("sin", "cos", "tan"):
        s, c = sincos(a)
        sh, ch = unary("sinh", b), unary("cosh", b)
        p, q = complex(s * ch, c * sh), complex(c * ch, -s * sh)
        return p if name == "sin" else q if name == "cos" else p / q
    if name in ("sinh", "cosh", "tanh"):
        v = complex_unary(name[:-1], 1j * x)
        return v if name == "cosh" else -1j * v
    if name == "arctan":
        z = _inverse_tanh(-b, a)
        return complex(z.imag, -z.real)
    if name == "arctanh":
        return _inverse_tanh(a, b)
    if name == "arcsinh":
        z = _inverse_sine(-b, a)
        return complex(z.imag, -z.real)
    if name == "arccosh":
        z = _inverse_sine(a, b, True)
        return complex(abs(z.imag), copysign(z.real, b))
    if name in ("arcsin", "arccos"):
        return _inverse_sine(a, b, name == "arccos")
    raise TypeError("unsupported complex operation")


def unary(name, x):
    if isinstance(x, complex):
        return complex_unary(name, x)
    if name == "sqrt":
        return sqrt(x)
    if name == "cbrt":
        if not x or not finite(x):
            return x
        m, e = frexp(abs(x))
        y = exp((log(m) + (e % 3) * _ln2) / 3)
        return copysign(ldexp(y, e // 3), x)
    if name == "exp":
        return exp(x)
    if name == "exp2":
        if not finite(x) or abs(x) > 1100:
            return exp(x)
        k = round(x)
        return ldexp(exp((x - k) * _ln2), k)
    if name == "expm1":
        return _wide_math.expm1(x)
    if name == "log":
        return log(x)
    if name in ("log2", "log10"):
        return _wide_math.logarithm(x, 2 if name == "log2" else 10)
    if name == "log1p":
        return _wide_math.log1p(x)
    if name in ("degrees", "rad2deg"):
        return x * (180.0 / pi)
    if name in ("radians", "deg2rad"):
        return x * (pi / 180.0)
    if name == "tan":
        return _wide_math.tangent(x, _HALF_PI_1152)
    if name in ("sin", "cos"):
        s, c = sincos(x)
        return s if name == "sin" else c
    if name == "arctan":
        return atan(x)
    if name in ("arcsin", "arccos"):
        return _wide_math.inverse_sine(x, name == "arccos")
    a = abs(x)
    if name == "tanh":
        v = expm1(-2 * a)
        return copysign(-v / (2 + v), x)
    if name == "cosh":
        return exp(a - _ln2) + 0.5 * exp(-a)
    if name in ("sinh", "arccosh", "arcsinh", "arctanh"):
        return _wide_math.hyperbolic(name, x)
    raise ValueError(name)
