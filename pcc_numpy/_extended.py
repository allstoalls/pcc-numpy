"""Long double storage and basic arithmetic with integer significands.

The x86 SysV ABI stores an explicit integer bit and six bytes of padding.
AArch64 Linux stores IEEE binary128. Other supported targets use binary64.
"""

import re
import sys


def _layout():
    # The interpreter's target, including when running under translation.
    target = getattr(sys.implementation, "_multiarch", "")
    if sys.platform in ("linux", "darwin"):
        if "x86_64" in target:
            return 63
        if target.startswith(("aarch64-linux", "arm64-linux")):
            return 112
        import os

        machine = os.uname().machine
        if machine == "x86_64":
            return 63
        if sys.platform == "linux" and machine in ("aarch64", "arm64"):
            return 112
    return 52


MANTISSA = _layout()
SIZE = 8 if MANTISSA == 52 else 16
_BIAS = 16383
_INF = float("inf")


def _quotient(n, d):
    q, r = divmod(n, d)
    return q + (2 * r > d or (2 * r == d and q & 1))


def _pack(n, d, precision):
    """Round a signed rational to nearest, with ties to even."""
    field = 64 if precision == 63 else 112
    sign = int(n < 0) << (field + 15)
    if not n:
        return 0
    n = abs(n)
    exponent = n.bit_length() - d.bit_length()
    if n < d << exponent if exponent >= 0 else n << -exponent < d:
        exponent -= 1
    exponent = max(1 - _BIAS, exponent)
    shift = precision - exponent
    mantissa = _quotient(n << shift, d) if shift >= 0 else _quotient(n, d << -shift)
    if mantissa >= 2 << precision:
        mantissa >>= 1
        exponent += 1
    code = exponent + _BIAS if mantissa >= 1 << precision else 0
    if code >= 32767:
        code = 32767
        mantissa = 1 << precision
    if precision == 112:
        mantissa &= (1 << precision) - 1
    return sign | code << field | mantissa


def encode(value, precision=MANTISSA):
    if isinstance(value, (WideFloat, _RawSpecial)) and value.precision == precision:
        return value.bits
    if isinstance(value, (str, bytes)):
        text = value.decode() if isinstance(value, bytes) else value
        m = re.fullmatch(
            r"([+-]?)([0-9]*)(?:\.([0-9]*))?(?:[eE]([+-]?[0-9]+))?", text.strip()
        )
        if m and (m[2] or m[3]):
            frac = m[3] or ""
            n = int(m[1] + m[2] + frac)
            scale = int(m[4] or 0) - len(frac)
            if n and -10000 <= scale <= 10000:
                return _pack(n * 10 ** max(0, scale), 10 ** max(0, -scale), precision)
        value = float(text)
    if isinstance(value, int):
        return _pack(value, 1, precision)
    x = float(value)
    if x and -_INF < x < _INF:
        return _pack(*x.as_integer_ratio(), precision)
    field = 64 if precision == 63 else 112
    negative = x < 0 or (x == 0 and str(x).startswith("-"))
    sign = int(negative) << (field + 15)
    if x == 0:
        return sign
    integer_bit = 1 << 63 if precision == 63 else 0
    return (
        sign
        | (32767 << field)
        | integer_bit
        | ((1 << (precision - 1)) if x != x else 0)
    )


class _RawSpecial(float):
    """Preserve storage for a noncanonical zero, infinity or NaN."""

    def __new__(cls, value, bits, precision):
        obj = super().__new__(cls, value)
        obj.bits, obj.precision = bits, precision
        return obj

    def __reduce__(self):
        return decode, (self.bits, self.precision)


def decode(bits, precision=MANTISSA):
    # Padding is outside the exponent and sign, but is still part of a
    # scalar's byte representation. A byte swap can move data into it.
    field = 64 if precision == 63 else 112
    negative = (bits >> (field + 15)) & 1
    exponent = (bits >> field) & 32767
    n = bits & ((1 << field) - 1)
    if exponent == 32767:
        value = -_INF if negative else _INF
        if n & ((1 << precision) - 1):
            value = float("nan")
        return _RawSpecial(value, bits, precision)
    if precision == 112 and exponent:
        n |= 1 << precision
    if not n:
        value = -0.0 if negative else 0.0
        if bits != negative << (field + 15):
            return _RawSpecial(value, bits, precision)
        return value
    shift = max(1, exponent) - _BIAS - precision
    shift_down = min(-shift, (n & -n).bit_length() - 1) if shift < 0 else 0
    n >>= shift_down
    shift += shift_down
    if negative:
        n = -n
    return WideFloat(n << max(shift, 0), 1 << max(-shift, 0), bits, precision)


class WideFloat(float):
    """Keep the exact represented ratio alongside a float for Python protocols."""

    def __new__(cls, n, d, bits, precision):
        try:
            value = n / d
        except OverflowError:
            value = -_INF if n < 0 else _INF
        obj = super().__new__(cls, value)
        obj.n, obj.d, obj.bits, obj.precision = n, d, bits, precision
        return obj

    def as_integer_ratio(self):
        return self.n, self.d

    def __str__(self):
        from ._printing import scalar_string
        from ._dtype import dtype

        return scalar_string(self, dtype("g"))

    def __repr__(self):
        return str(self)

    def __bool__(self):
        return True

    def __int__(self):
        return (-1 if self.n < 0 else 1) * (abs(self.n) // self.d)

    def __hash__(self):
        prime = sys.hash_info.modulus
        h = abs(self.n) * pow(self.d, -1, prime) % prime
        if self.n < 0:
            h = -h
        return -2 if h == -1 else h

    @property
    def real(self):
        return self

    def conjugate(self):
        return self

    def __pos__(self):
        return self

    def __neg__(self):
        return decode(
            self.bits ^ (1 << (79 if self.precision == 63 else 127)), self.precision
        )

    def __abs__(self):
        return self if self.n > 0 else -self

    def _ratio(self, other):
        if (
            isinstance(other, (int, WideFloat))
            or isinstance(other, float)
            and -_INF < other < _INF
        ):
            return other.as_integer_ratio()
        return None

    def _compare(self, other):
        ratio = self._ratio(other)
        if ratio is None:
            if isinstance(other, float) and other == other:
                return -1 if other > 0 else 1
            return float(self) - other
        n, d = ratio
        return self.n * d - n * self.d

    def __eq__(self, other):
        if not isinstance(other, (int, float)):
            return NotImplemented
        return self._compare(other) == 0

    def __ne__(self, other):
        return not self == other

    def __lt__(self, other):
        return self._compare(other) < 0

    def __le__(self, other):
        return self._compare(other) <= 0

    def __gt__(self, other):
        return self._compare(other) > 0

    def __ge__(self, other):
        return self._compare(other) >= 0

    def _rounded(self, n, d):
        if d < 0:
            n, d = -n, -d
        return decode(_pack(n, d, self.precision), self.precision)

    def __add__(self, other):
        ratio = self._ratio(other)
        if ratio is None:
            return float(self) + other
        n, d = ratio
        return self._rounded(self.n * d + n * self.d, self.d * d)

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        ratio = self._ratio(other)
        if ratio is None:
            return float(self) * other
        n, d = ratio
        if not n:
            return (-1.0 if self.n < 0 else 1.0) * other
        return self._rounded(self.n * n, self.d * d)

    __rmul__ = __mul__

    def __truediv__(self, other):
        ratio = self._ratio(other)
        if ratio is None or not ratio[0]:
            return float(self) / other
        n, d = ratio
        return self._rounded(self.n * d, self.d * n)

    def __rtruediv__(self, other):
        ratio = self._ratio(other)
        if ratio is None:
            return other / float(self)
        n, d = ratio
        return self._rounded(n * self.d, d * self.n)

    def __divmod__(self, other):
        ratio = self._ratio(other)
        if ratio is None or not ratio[0]:
            return divmod(float(self), other)
        n, d = ratio
        quotient, remainder = divmod(self.n * d, n * self.d)
        q = self._rounded(quotient, 1)
        r = self._rounded(remainder, d * self.d)
        if not remainder and n < 0:
            r = -0.0
        return q, r

    def __rdivmod__(self, other):
        ratio = self._ratio(other)
        if ratio is None:
            return divmod(other, float(self))
        n, d = ratio
        quotient, remainder = divmod(n * self.d, self.n * d)
        q = self._rounded(quotient, 1)
        r = self._rounded(remainder, d * self.d)
        if not n:
            import math

            if (math.copysign(1, other) < 0) != (self.n < 0):
                q = -0.0
        if not remainder and self.n < 0:
            r = -0.0
        return q, r


class WideComplex(complex):
    """Preserve both long double components during basic complex operations."""

    def __new__(cls, real, imag):
        value = super().__new__(cls, float(real), float(imag))
        value._real, value._imag = real, imag
        return value

    @property
    def real(self):
        return self._real

    @property
    def imag(self):
        return self._imag

    def __bool__(self):
        return bool(self.real or self.imag)

    def __abs__(self):
        from ._elementary import hypot

        return hypot(self.real, self.imag)

    def conjugate(self):
        return WideComplex(self.real, -self.imag)

    def __eq__(self, other):
        if not isinstance(other, (float, int, complex)):
            return NotImplemented
        return self.real == other.real and self.imag == other.imag

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        h = hash(self.real) + sys.hash_info.imag * hash(self.imag)
        limit = 1 << (sys.hash_info.width - 1)
        h = (h + limit) % (2 * limit) - limit
        return -2 if h == -1 else h

    def __pos__(self):
        return self

    def __neg__(self):
        return WideComplex(-self.real, -self.imag)

    def __add__(self, other):
        if not isinstance(other, (float, int, complex)):
            return NotImplemented
        return WideComplex(self.real + other.real, self.imag + other.imag)

    __radd__ = __add__

    def __sub__(self, other):
        if not isinstance(other, (float, int, complex)):
            return NotImplemented
        return self + (-other)

    def __rsub__(self, other):
        if not isinstance(other, (float, int, complex)):
            return NotImplemented
        return -self + other

    def __mul__(self, other):
        if not isinstance(other, (float, int, complex)):
            return NotImplemented
        a, b, c, d = self.real, self.imag, other.real, other.imag
        return WideComplex(a * c - b * d, a * d + b * c)

    __rmul__ = __mul__

    def __truediv__(self, other):
        if not isinstance(other, (float, int, complex)):
            return NotImplemented
        a, b, c, d = self.real, self.imag, other.real, other.imag
        if abs(c) >= abs(d):
            ratio = d / c
            scale = c + d * ratio
            return WideComplex((a + b * ratio) / scale, (b - a * ratio) / scale)
        ratio = c / d
        scale = d + c * ratio
        return WideComplex((a * ratio + b) / scale, (b * ratio - a) / scale)

    def __rtruediv__(self, other):
        if not isinstance(other, (float, int, complex)):
            return NotImplemented
        return WideComplex(other.real, other.imag) / self
