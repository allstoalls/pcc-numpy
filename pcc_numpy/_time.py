"""Integer ticks for datetime64 and timedelta64, with a Unix epoch."""

from ._scalars import generic, signedinteger

NAT = -(1 << 63)
UNITS = ("Y", "M", "W", "D", "h", "m", "s", "ms", "us", "ns", "ps", "fs", "as")
_SCALE = {"W": 604800, "D": 86400, "h": 3600, "m": 60, "s": 1}
_FACTORS = {unit: value * 10**18 for unit, value in _SCALE.items()}
for i, unit in enumerate(UNITS[7:]):
    _FACTORS[unit] = 10 ** (15 - i * 3)


def unpack(unit):
    suffix = unit.lstrip("0123456789")
    if suffix not in UNITS and suffix != "generic":
        raise TypeError("invalid datetime unit")
    step = int(unit[: len(unit) - len(suffix)] or 1)
    if step <= 0:
        raise TypeError("invalid datetime multiplier")
    return suffix, step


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


def parse_date(text):
    if text.lower() == "nat":
        return NAT, "generic"
    date, _, time = text.replace(" ", "T").partition("T")
    parts = [int(s) for s in date.split("-")]
    year = parts[0]
    if len(parts) == 1:
        return year - 1970, "Y"
    month = parts[1]
    start = _month_start(year, month)
    if len(parts) == 2:
        return (year - 1970) * 12 + month - 1, "M"
    end = _month_start(year + 1, 1) if month == 12 else _month_start(year, month + 1)
    day = start + parts[2] - 1
    if len(parts) != 3 or day < start or day >= end:
        raise ValueError("invalid date")
    if not time:
        return day, "D"
    clock, _, fraction = time.partition(".")
    fields = clock.split(":")
    unit = UNITS[len(fields) + 3]
    ticks = day
    for value, limit in zip(fields, (24, 60, 60)):
        if not 0 <= int(value) < limit:
            raise ValueError("invalid time")
        ticks = ticks * limit + int(value)
    if fraction:
        length = 3 * ((len(fraction) + 2) // 3)
        unit = UNITS[6 + length // 3]
        ticks = ticks * 10**length + int(fraction.ljust(length, "0"))
    return ticks, unit


class _Time(generic):
    def __new__(cls, value="NaT", unit=None):
        if isinstance(value, _Time):
            source = value.unit
        elif isinstance(value, str) and (cls is datetime64 or value.lower() == "nat"):
            value, source = parse_date(value)
        else:
            source = "generic"
        if isinstance(unit, tuple):
            unit = str(unit[1]) + unit[0]
        unit = unit or source
        unpack(unit)
        ticks = rescale(int(value), source, unit, cls is datetime64)
        if issubclass(cls, int):
            obj = int.__new__(cls, ticks)
        else:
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

    def __repr__(self):
        return str(self)


class datetime64(_Time):
    def __int__(self):
        return self._ticks

    def __hash__(self):
        return hash(self._ticks)

    def __eq__(self, other):
        if not isinstance(other, datetime64):
            return NotImplemented
        if self._ticks == NAT or other._ticks == NAT:
            return False
        unit = UNITS[
            max(UNITS.index(u) if u in UNITS else 0 for u in (self.unit, other.unit))
        ]
        return rescale(self, self.unit, unit, True) == rescale(
            other, other.unit, unit, True
        )

    def __add__(self, other):
        from ._ops import add

        return add(self, other)

    __radd__ = __add__

    def __sub__(self, other):
        from ._ops import subtract

        return subtract(self, other)

    def __str__(self):
        if self._ticks == NAT:
            return "NaT"
        unit, _ = unpack(self.unit)
        days = rescale(self, self.unit, "D", True)
        y, m, d = _ymd(days)
        text = f"{y:04d}-{m:02d}-{d:02d}"
        if unit in ("Y", "M", "W", "D"):
            return text[: {"Y": 4, "M": 7, "W": 10, "D": 10}[unit]]
        ticks = rescale(self, self.unit, "as", True) % _FACTORS["D"]
        seconds, fraction = divmod(ticks, 10**18)
        clock = f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}.{fraction:018d}"
        length = {"h": 2, "m": 5, "s": 8}.get(unit, 9 + (UNITS.index(unit) - 6) * 3)
        return text + "T" + clock[:length]


class timedelta64(_Time, signedinteger, int):
    def __str__(self):
        if self == NAT:
            return "NaT"
        return f"{int(self)} {self.unit}"


def datetime_data(spec):
    from ._dtype import dtype

    dt = spec.dtype if isinstance(spec, _Time) else dtype(spec)
    if dt.kind not in "mM":
        raise TypeError("expected a datetime or timedelta dtype")
    return unpack(dt.unit)
