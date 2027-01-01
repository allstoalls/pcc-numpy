"""Guard bits for elementary functions with cancellation-prone reductions.

Use binary fixed point for the reduced argument and series. Round only the
final quotient to the target Python float. All shifts operate on Python ints.
"""

_BITS = 160
_ONE = 1 << _BITS
_INF = float("inf")
_NAN = float("nan")


def _scaled(x):
    n, d = float(x).as_integer_ratio()
    return (n << _BITS) // d


def _root(n):
    """Floor of the square root of a nonnegative integer."""
    if not n:
        return 0
    x = 1 << ((n.bit_length() + 1) // 2)
    while True:
        y = (x + n // x) // 2
        if y >= x:
            return x
        x = y


def _series(n, d, alternating=False):
    """atan or atanh for |n/d| <= 1/2."""
    t = (abs(n) << _BITS) // d
    t2 = t * t >> _BITS
    s = 0
    i = 1
    while t:
        part = t // i
        s = s - part if alternating and i % 4 == 3 else s + part
        t = t * t2 >> _BITS
        i += 2
    return -s if n < 0 else s


_LN2 = 2 * _series(1, 3)
_HALF_PI = 8 * _series(1, 5, True) - 2 * _series(1, 239, True)


def _log(n, d):
    """Reduce a positive rational to [1,2), then use log(x)=2 atanh((x-1)/(x+1))."""
    e = n.bit_length() - d.bit_length()
    if e >= 0:
        d <<= e
    else:
        n <<= -e
    if n < d:
        e -= 1
        n *= 2
    return e * _LN2 + 2 * _series(n - d, n + d)


_LN10 = _log(10, 1)


def log_magnitude(a, b, add_one=False):
    """Compute log of the norm without rounding a near-unit norm to 1."""
    x, dx = float(a).as_integer_ratio()
    y, dy = float(b).as_integer_ratio()
    if add_one:
        x += dx
    scale = max(dx, dy)
    x *= scale // dx
    y *= scale // dy
    norm = x * x + y * y
    if not norm:
        return -_INF
    square = scale * scale
    delta = norm - square
    if (abs(delta) << 54) < square:
        return delta / (2 * square)
    return _log(norm, square) / (2 * _ONE)


def logarithm(x, base):
    if x != x or x < 0:
        return _NAN
    if x == 0:
        return -_INF
    if x == _INF:
        return _INF
    return _log(*float(x).as_integer_ratio()) / (_LN2 if base == 2 else _LN10)


def log1p(x):
    if abs(x) < 2.0**-54 or x == _INF:
        return x
    if x == -1:
        return -_INF
    if x < -1 or x != x:
        return _NAN
    n, d = float(x).as_integer_ratio()
    return _log(d + n, d) / _ONE


def _exp(t):
    k = (t + _LN2 // 2) // _LN2
    r = t - k * _LN2
    v = _ONE
    for i in range(32, 0, -1):
        v = _ONE + v * r // (_ONE * i)
    return v << k if k >= 0 else v >> -k


def expm1(x):
    if x != x or abs(x) < 2.0**-54:
        return x
    if x > 709.782712893384:
        return _INF
    if x < -38:
        return -1.0
    return (_exp(_scaled(x)) - _ONE) / _ONE


def hyperbolic(name, x):
    if x != x:
        return x
    a = abs(x)
    if name == "arccosh":
        if x < 1:
            return _NAN
        if x == _INF:
            return x
        t = _scaled(x)
        return _log(t + _root(t * t - _ONE * _ONE), _ONE) / _ONE
    if a < 2.0**-54:
        return x
    if name == "arctanh":
        if a > 1:
            return _NAN
        if a == 1:
            return -_INF if x < 0 else _INF
        t = _scaled(a)
        v = _log(_ONE + t, _ONE - t) / (2 * _ONE)
    elif name == "arcsinh":
        if a == _INF:
            return x
        t = _scaled(a)
        v = _log(t + _root(t * t + _ONE * _ONE), _ONE) / _ONE
    else:
        if a > 710.4758600739439:
            return -_INF if x < 0 else _INF
        t = _scaled(a)
        v = (_exp(t) - _exp(-t)) / (2 * _ONE)
    return -v if x < 0 else v


def inverse_sine(x, cosine):
    if abs(x) > 1 or x != x:
        return _NAN
    if not cosine and abs(x) < 2.0**-54:
        return x
    a = _scaled(abs(x))
    b = _root(_ONE * _ONE - a * a)
    u, v = (b, a) if cosine else (a, b)
    complement = u > v
    if complement:
        u, v = v, u
    if u * 2 > v:
        angle = _HALF_PI // 2 + _series(u - v, u + v, True)
    else:
        angle = _series(u, v, True)
    if complement:
        angle = _HALF_PI - angle
    if x < 0:
        angle = 2 * _HALF_PI - angle if cosine else -angle
    return angle / _ONE


def tangent(x, half_pi):
    if abs(x) < 2.0**-54:
        return x
    if abs(x) == _INF or x != x:
        return _NAN
    n, d = float(x).as_integer_ratio()
    full = (n << 1152) // d
    k = (full + half_pi // 2) // half_pi
    r = (full - k * half_pi) >> (1152 - _BITS)
    sine, cosine = _sincos(r)
    return -cosine / sine if k % 2 else sine / cosine


def _sincos(r):
    """Integer sine and cosine of a reduced angle in fixed-point radians."""
    t = -r * r
    sine = cosine = _ONE
    for j in range(36, 0, -2):
        sine = _ONE + sine * t // (_ONE * _ONE * j * (j + 1))
        cosine = _ONE + cosine * t // (_ONE * _ONE * j * (j - 1))
    return sine * r >> _BITS, cosine


def phase(k, n):
    """Return cos and sin of 2*pi*k/n with exact quadrant rotations."""
    q = (8 * k + n) // (2 * n)
    s, c = _sincos(((4 * k - q * n) * _HALF_PI) // n)
    return ((c, s), (-s, c), (-c, -s), (s, -c))[q % 4]
