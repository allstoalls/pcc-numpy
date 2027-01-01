"""Integer ticks for datetime64 and timedelta64, with a Unix epoch."""

import datetime as pytime
import operator
import re
import warnings
from functools import lru_cache
from math import gcd
from ._scalars import generic, signedinteger, _legacy

NAT = -(1 << 63)
UNITS = ("Y", "M", "W", "D", "h", "m", "s", "ms", "us", "ns", "ps", "fs", "as")
_SCALE = {"W": 604800, "D": 86400, "h": 3600, "m": 60, "s": 1}
_FACTORS = {unit: value * 10**18 for unit, value in _SCALE.items()}
for i, unit in enumerate(UNITS[7:]):
    _FACTORS[unit] = 10 ** (15 - i * 3)


def _unit_name(unit, step):
    return (str(step) if step != 1 else "") + unit


@lru_cache(maxsize=256)
def unpack(unit):
    suffix = unit.lstrip("0123456789")
    if suffix not in UNITS and suffix != "generic":
        raise TypeError(f"Invalid datetime unit {unit!r}")
    n = int(unit[: -len(suffix)] or 1)
    if n <= 0 or n > 2147483647:
        raise TypeError("invalid datetime multiplier")
    return suffix, n


@lru_cache(maxsize=256)
def normalize_unit(unit):
    if isinstance(unit, bytes):
        unit = unit.decode("ascii")
    if isinstance(unit, tuple):
        if len(unit) == 4 and unit[3] is None:
            name, step, divisor, _ = unit
            if isinstance(name, bytes):
                name = name.decode("ascii")
            return normalize_unit(
                f"{operator.index(step)}{name}/{operator.index(divisor)}"
            )
        if len(unit) != 2:
            raise TypeError("invalid datetime unit tuple")
        name, step = unit
        if isinstance(name, bytes):
            name = name.decode("ascii")
        unit = _unit_name(name, operator.index(step))
    if not isinstance(unit, str):
        raise TypeError("time unit must be a string or pair")
    if unit.startswith("[") and unit.endswith("]"):
        unit = unit[1:-1]
    unit = unit.replace("μs", "us").replace("µs", "us")
    spec, sep, denom = unit.partition("/")
    base, n = unpack(spec)
    if not sep:
        return _unit_name(base, n)
    divisor = int(denom)
    if divisor <= 0:
        raise ValueError("invalid time divisor")
    if base == "Y":
        options = [("M", 12), ("W", 52), ("D", 365)]
    elif base == "M":
        options = [("W", 4), ("D", 30), ("h", 720)]
    else:
        options = [
            (other, _FACTORS[base] // _FACTORS[other])
            for other in UNITS[UNITS.index(base) :]
        ]
    for name, factor in options:
        if factor % divisor == 0:
            return _unit_name(name, n * (factor // divisor))
    raise ValueError("Cannot represent a fraction of the smallest time unit")


def common_unit(left, right, date):
    if left == right or right == "generic":
        return left
    if left == "generic":
        return right
    a, x = unpack(left)
    b, y = unpack(right)
    if UNITS.index(a) > UNITS.index(b):
        a, x, b, y = b, y, a, x
    if a in ("Y", "M"):
        if b in ("Y", "M"):
            factor = 12 if a != b else 1
        elif not date:
            raise TypeError(
                "Cannot get a common metadata divisor for nonlinear timedelta units"
            )
        else:
            factor = 1
    else:
        factor = _FACTORS[a] // _FACTORS[b]
        if factor > 2**56:
            raise OverflowError("datetime conversion factor overflow")
    return _unit_name(b, gcd(x * factor, y))


def can_cast_time(a, b, casting):
    if a.kind != b.kind:
        return (
            b.kind == "m"
            and a.kind in "biu"
            and (casting == "same_kind" or a.char not in "LQ")
        )
    if a.unit == "generic":
        return True
    if b.unit == "generic":
        return False
    src, n = unpack(a.unit)
    dest, m = unpack(b.unit)
    if (src in ("Y", "M")) != (dest in ("Y", "M")):
        return a.kind == "M" and (casting == "same_kind" or src in ("Y", "M"))
    if casting == "same_kind":
        return True
    factors = {"Y": 12, "M": 1} if src in ("Y", "M") else _FACTORS
    return (n * factors[src]) % (m * factors[dest]) == 0


def _year_start(year):
    y = year - 1
    return 365 * y + y // 4 - y // 100 + y // 400 - 719162


def _month_start(year, month):
    if not 1 <= month <= 12:
        raise ValueError("month out of range")
    leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    return (
        _year_start(year)
        + (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334)[month - 1]
        + (month > 2 and leap)
    )


def _ymd(days):
    year = 1970 + days * 400 // 146097
    while _year_start(year) > days:
        year -= 1
    while _year_start(year + 1) <= days:
        year += 1
    month = 1
    while month < 12 and _month_start(year, month + 1) <= days:
        month += 1
    return year, month, days - _month_start(year, month) + 1


def cast_ticks(value, source, target, date):
    """Convert stored int64 ticks, including overflow of intermediate products."""
    if value == NAT or source == target or "generic" in (source, target):
        return value
    a, sa = unpack(source)
    b, sb = unpack(target)

    def signed(x):
        return ((x - NAT) & ((1 << 64) - 1)) + NAT

    if date and (a in ("Y", "M") or b in ("Y", "M")):
        if a == "W":
            a, sa = "D", sa * 7
        return signed(rescale(signed(value * sa), a, target, True))

    def length(unit):
        # 400 years contain 146097 days. Use 4800 months as a common denominator.
        if unit in ("Y", "M"):
            return (12 if unit == "Y" else 1) * 146097 * _FACTORS["D"]
        return 4800 * _FACTORS[unit]

    numerator, denominator = sa * length(a), sb * length(b)
    factor = gcd(numerator, denominator)
    numerator //= factor
    denominator //= factor
    product = signed(value * numerator)
    if value < 0:
        product = signed(product - (denominator - 1))
    return -(abs(product) // denominator) if product < 0 else product // denominator


def rescale(value, source, target, date):
    value = int(value)
    if value == NAT or source == target or "generic" in (source, target):
        return value
    a, sa = unpack(source)
    b, sb = unpack(target)
    value *= sa
    if a in ("Y", "M"):
        months = value * (12 if a == "Y" else 1)
        if b in ("Y", "M"):
            return months // (sb * (12 if b == "Y" else 1))
        if date:
            value = _month_start(1970 + months // 12, months % 12 + 1)
            a = "D"
        else:
            return months * 146097 * _FACTORS["D"] // (4800 * sb * _FACTORS[b])
    if b in ("Y", "M"):
        days = value * _FACTORS[a] // _FACTORS["D"]
        if date:
            year, month, _ = _ymd(days)
            months = (year - 1970) * 12 + month - 1
        else:
            months = days * 4800 // 146097
        return months // (sb * (12 if b == "Y" else 1))
    return value * _FACTORS[a] // (sb * _FACTORS[b])


_ISO = re.compile(
    r"([+-]?\d+)(?:-(\d\d)(?:-(\d\d)(?:[T ](\d\d)"
    r"(?::(\d\d)(?::(\d\d)(?:\.(\d{0,18}))?)?)?"
    r"(Z|[+-]\d\d(?::?\d\d)?)?)?)?)?"
)


def _timezone_warning():
    warnings.warn(
        "no explicit representation of timezones available for np.datetime64",
        UserWarning,
        stacklevel=3,
    )


def parse_date(text):
    if isinstance(text, bytes):
        text = text.decode("ascii")
    if text.lower() in ("nat", ""):
        return NAT, "generic"
    if text.lower() == "today":
        text = pytime.date.today().isoformat()
    elif text.lower() == "now":
        now = pytime.datetime.now(pytime.timezone.utc)
        text = now.replace(tzinfo=None, microsecond=0).isoformat()
    match = _ISO.fullmatch(text.strip())
    if not match:
        raise ValueError(f"Error parsing datetime string {text!r}")
    year, month, day, hour, minute, second, fraction, tz = match.groups()
    year = int(year)
    if month is None:
        return year - 1970, "Y"
    month = int(month)
    first = _month_start(year, month)
    if day is None:
        return (year - 1970) * 12 + month - 1, "M"
    day = first + int(day) - 1
    end = _year_start(year + 1) if month == 12 else _month_start(year, month + 1)
    if not first <= day < end:
        raise ValueError("invalid day")
    if hour is None:
        return day, "D"
    unit = "h" if minute is None else "m" if second is None else "s"
    seconds = day
    for t, bound in ((hour, 24), (minute, 60), (second, 60)):
        if int(t or 0) >= bound:
            raise ValueError("invalid time")
        seconds = seconds * bound + int(t or 0)
    if tz:
        _timezone_warning()
        if tz != "Z":
            offset = tz[1:].replace(":", "")
            h, m = int(offset[:2]), int(offset[2:] or 0)
            if h >= 24 or m >= 60:
                raise ValueError("invalid timezone offset")
            seconds -= (1 if tz[0] == "+" else -1) * (h * 3600 + m * 60)
    if fraction:
        n = (len(fraction) + 2) // 3
        digits = 3 * n
        return seconds * 10**digits + int(fraction.ljust(digits, "0")), UNITS[6 + n]
    return seconds // _SCALE[unit], unit


def time_parts(value, date):
    if isinstance(value, _Time):
        return int(value), value.unit
    if value is None:
        return NAT, "generic"
    if isinstance(value, pytime.datetime) and date:
        if value.tzinfo is not None:
            _timezone_warning()
            value = value.astimezone(pytime.timezone.utc).replace(tzinfo=None)
        return time_parts(value - pytime.datetime(1970, 1, 1), False)
    if isinstance(value, pytime.date) and date:
        return (value - pytime.date(1970, 1, 1)).days, "D"
    if isinstance(value, pytime.timedelta) and not date:
        return (value.days * 86400 + value.seconds) * 1000000 + value.microseconds, "us"
    if isinstance(value, (str, bytes)):
        if isinstance(value, bytes):
            value = value.decode("ascii")
        if date or value.lower() in ("nat", ""):
            return parse_date(value)
        return int(value), "generic"
    if hasattr(value, "_storage") and not value.ndim:
        return time_parts(value[()], date)
    if getattr(type(value), "_object_scalar", False):
        raise TypeError("custom scalar cannot be converted to a date")
    if hasattr(value, "__index__"):
        return operator.index(value), "generic"
    raise ValueError("Could not convert object to time scalar")


def discover_unit(values, date):
    unit = "generic"
    for value in values:
        if (
            isinstance(value, generic)
            and not isinstance(value, _Time)
            and value.dtype.kind in "iufcb"
        ):
            continue
        if isinstance(value, int) and not isinstance(value, _Time):
            continue
        _, source = time_parts(value, date)
        unit = common_unit(unit, source, date)
    return unit


def as_python(ticks, unit, date):
    if ticks == NAT:
        return None
    base, n = unpack(unit)
    if base in ("ns", "ps", "fs", "as", "generic"):
        return int(ticks)
    if not date and base in ("Y", "M"):
        return int(ticks)
    try:
        if date and base in ("Y", "M", "W", "D"):
            return pytime.date(1970, 1, 1) + pytime.timedelta(
                days=rescale(ticks, unit, "D", True)
            )
        delta = pytime.timedelta(microseconds=rescale(ticks, unit, "us", date))
        return pytime.datetime(1970, 1, 1) + delta if date else delta
    except OverflowError:
        return int(ticks)


_DEFAULT = object()


class _Time(generic):
    def __new__(cls, value=_DEFAULT, unit=None):
        date = issubclass(cls, datetime64)
        if value is _DEFAULT:
            value = None if date else 0
        ticks, source = time_parts(value, date)
        unit = source if unit is None else normalize_unit(unit)
        if unit == "generic" and source != "generic":
            unit = source
        if unit == "generic" and date and ticks != NAT:
            raise ValueError(
                "Converting an integer to a NumPy datetime requires a specified unit"
            )
        if (
            not date
            and source != "generic"
            and unit != "generic"
            and (unpack(source)[0] in ("Y", "M")) != (unpack(unit)[0] in ("Y", "M"))
        ):
            raise TypeError(
                "Cannot convert between nonlinear and fixed timedelta units"
            )
        ticks = rescale(ticks, source, unit, date)
        if not NAT <= ticks < 1 << 63:
            raise OverflowError("datetime value out of range")
        return cls._from_ticks(ticks, unit)

    @classmethod
    def _from_ticks(cls, ticks, unit):
        """Wrap already stored ticks, including unitless datetime arrays."""
        obj = object.__new__(cls)
        obj._ticks = ticks
        obj.unit = unit
        return obj

    @property
    def dtype(self):
        from ._dtype import dtype

        return dtype(
            ("M8" if isinstance(self, datetime64) else "m8") + "[" + self.unit + "]"
        )

    def item(self, *args):
        if args:
            return super().item(*args)
        return as_python(self._ticks, self.unit, isinstance(self, datetime64))

    def __reduce__(self):
        return type(self), (self._ticks, self.unit)

    def _canonical(self):
        if self.unit == "generic":
            return self._ticks
        if isinstance(self, timedelta64) and unpack(self.unit)[0] in ("Y", "M"):
            return rescale(self._ticks, self.unit, "M", False)
        return rescale(self._ticks, self.unit, "as", isinstance(self, datetime64))

    def __hash__(self):
        if self._ticks == NAT:
            return object.__hash__(self)
        if self.unit == "generic":
            raise ValueError("cannot hash a generic time interval")
        n = self._canonical()
        if isinstance(self, timedelta64) and unpack(self.unit)[0] in ("Y", "M"):
            return hash(("M", n))
        if not n % 10**12:
            try:
                delta = pytime.timedelta(microseconds=n // 10**12)
                if isinstance(self, datetime64):
                    return hash(pytime.datetime(1970, 1, 1) + delta)
                return hash(delta)
            except OverflowError:
                pass
        return hash(n)

    def _compare(self, other, op):
        date = isinstance(self, datetime64)
        if not isinstance(other, _Time):
            if (date and isinstance(other, pytime.date)) or (
                not date and isinstance(other, pytime.timedelta)
            ):
                other = type(self)(other)
            elif not date and isinstance(other, int):
                return op(self._ticks, other)
            elif (
                not date
                and isinstance(other, generic)
                and other.dtype.kind in "biu"
                and other.dtype.char not in "LQ"
            ):
                from ._scalars import bool_

                return bool_(
                    op is operator.ne
                    if self._ticks == NAT
                    else op(self._ticks, int(other))
                )
            else:
                return NotImplemented
        if isinstance(other, datetime64) != date:
            return NotImplemented
        if self._ticks == NAT or other._ticks == NAT:
            return op is operator.ne
        if "generic" in (self.unit, other.unit):
            return op(self._ticks, other._ticks)
        return op(self._canonical(), other._canonical())

    def __eq__(self, other):
        return self._compare(other, operator.eq)

    def __ne__(self, other):
        return self._compare(other, operator.ne)

    def __lt__(self, other):
        return self._compare(other, operator.lt)

    def __le__(self, other):
        return self._compare(other, operator.le)

    def __gt__(self, other):
        return self._compare(other, operator.gt)

    def __ge__(self, other):
        return self._compare(other, operator.ge)

    def __add__(self, other):
        from ._ops import add

        return add(self, other)

    __radd__ = __add__

    def __sub__(self, other):
        from ._ops import subtract

        return subtract(self, other)

    def __rsub__(self, other):
        from ._ops import subtract

        return subtract(other, self)

    def __mul__(self, other):
        from ._ops import multiply

        if isinstance(other, (list, tuple)):
            return NotImplemented
        return multiply(self, other)

    def __rmul__(self, other):
        from ._ops import multiply

        if isinstance(other, (list, tuple)):
            return NotImplemented
        return multiply(other, self)

    def __truediv__(self, other):
        from ._ops import divide

        return divide(self, other)

    def __rtruediv__(self, other):
        from ._ops import divide

        return divide(other, self)

    def __floordiv__(self, other):
        from ._ops import floor_divide

        return floor_divide(self, other)

    def __rfloordiv__(self, other):
        from ._ops import floor_divide

        return floor_divide(other, self)

    def __mod__(self, other):
        from ._ops import remainder

        return remainder(self, other)

    def __rmod__(self, other):
        from ._ops import remainder

        return remainder(other, self)

    def __divmod__(self, other):
        from ._ops import divmod

        return divmod(self, other)

    def __rdivmod__(self, other):
        from ._ops import divmod

        return divmod(other, self)

    def __neg__(self):
        from ._ops import negative

        return negative(self)

    def __pos__(self):
        from ._ops import positive

        return positive(self)

    def __abs__(self):
        from ._ops import absolute

        return absolute(self)


def interval_math(name, x, y, kinds, flags):
    """Perform interval arithmetic on ticks in the common unit."""
    if kinds == "mm":
        missing = x == NAT or y == NAT
        if name == "divide":
            if missing:
                return float("nan")
            if y:
                return x / y
            flags.add("divide" if x else "invalid")
            return float("inf") if x > 0 else -float("inf") if x else float("nan")
        if missing or not y:
            if not missing or name != "remainder":
                flags.add("invalid" if missing else "divide")
            q, r = 0, NAT
        else:
            q, r = divmod(x, y)
        if name == "divmod":
            return q, r
        return r if name == "remainder" else q
    if kinds[1] == "m":
        x, y = y, x
    if x == NAT:
        return NAT
    if name == "multiply":
        result = x * y
    elif not y:
        flags.add("divide" if x else "invalid")
        return NAT
    elif isinstance(y, int):
        # Division by a number truncates toward zero even for floor_divide.
        result = abs(x) // abs(y)
        if (x < 0) != (y < 0):
            result = -result
    else:
        result = x / y
    if isinstance(result, float) and not NAT <= result < 1 << 63:
        flags.add("invalid")
        return NAT
    return int(result)


class datetime64(_Time):
    def __int__(self):
        return self._ticks

    def __repr__(self):
        text = str(self)
        extra = (
            f",'{self.unit}'"
            if self._ticks == NAT or unpack(self.unit)[1] != 1 or self.unit == "W"
            else ""
        )
        prefix = "numpy" if _legacy() <= 125 else "np"
        return f"{prefix}.datetime64('{text}'{extra})"

    def __str__(self):
        return format_datetime(self._ticks, self.unit)


def format_datetime(ticks, precision):
    """Format an unbounded integer, even if display precision exceeds int64."""
    if ticks == NAT:
        return "NaT"
    unit, n = unpack(precision)
    days = rescale(ticks, precision, "D", True)
    y, m, d = _ymd(days)
    if unit == "Y":
        return f"{y:04d}"
    if unit == "M":
        return f"{y:04d}-{m:02d}"
    text = f"{y:04d}-{m:02d}-{d:02d}"
    if unit in ("W", "D"):
        return text
    seconds, fraction = divmod(
        rescale(ticks, precision, "as", True) % _FACTORS["D"], 10**18
    )
    clock = f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}.{fraction:018d}"
    length = {"h": 2, "m": 5, "s": 8}.get(unit, 9 + (UNITS.index(unit) - 6) * 3)
    return text + "T" + clock[:length]


_NAMES = dict(
    zip(
        UNITS,
        "years months weeks days hours minutes seconds milliseconds microseconds nanoseconds picoseconds femtoseconds attoseconds".split(),
    )
)


class timedelta64(_Time, signedinteger):
    def __int__(self):
        return self._ticks

    def __bool__(self):
        return bool(self._ticks)

    def __repr__(self):
        prefix = "numpy" if _legacy() <= 125 else "np"
        if self._ticks == NAT:
            return f"{prefix}.timedelta64('NaT')"
        extra = "" if self.unit == "generic" else f",'{self.unit}'"
        return f"{prefix}.timedelta64({self._ticks}{extra})"

    def __str__(self):
        if self._ticks == NAT:
            return "NaT"
        unit, n = unpack(self.unit)
        return f"{self._ticks * n} {_NAMES.get(unit, 'generic time units')}"


def datetime_data(spec):
    from ._dtype import dtype

    dt = spec.dtype if isinstance(spec, _Time) else dtype(spec)
    if dt.kind not in "mM":
        raise TypeError("expected a datetime or timedelta dtype")
    return unpack(dt.unit)
