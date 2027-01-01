"""Business calendars and textual times on the integer datetime64 timeline."""

from ._array import asarray, ndarray
from ._dtype import can_cast
from ._selection import broadcast_arrays, _values
from ._time import format_datetime, NAT, UNITS, unpack, rescale
from ._ufunc import finish


def _days(dates):
    if isinstance(dates, ndarray) and (
        dates.dtype.kind != "M" or not can_cast(dates, "M8[D]")
    ):
        raise TypeError("dates must be safely convertible to days")
    return asarray(dates, "M8[D]")


class busdaycalendar:
    """busdaycalendar(weekmask='1111100', holidays=None)
    --

        A Monday-first week mask with normalized working-day exceptions.
    """

    def __init__(self, weekmask="1111100", holidays=None):
        if isinstance(weekmask, str):
            if len(weekmask) == 7 and set(weekmask) <= set("01"):
                mask = [s == "1" for s in weekmask]
            else:
                names = "Mon Tue Wed Thu Fri Sat Sun".split()
                mask = [False] * 7
                text = "".join(weekmask.split())
                for i in range(0, len(text), 3):
                    mask[names.index(text[i : i + 3])] = True
        else:
            mask = [bool(v) for v in weekmask]
        if len(mask) != 7 or not any(mask):
            raise ValueError("invalid weekmask")
        self._mask = tuple(mask)
        self._holidays = set()
        if holidays is not None:
            days = _days(holidays)
            if days.ndim != 1:
                raise ValueError("holidays must be a vector")
            self._holidays = {
                v for v in _values(days) if v != NAT and mask[(v + 3) % 7]
            }

    @property
    def weekmask(self):
        return asarray(self._mask, bool)

    @property
    def holidays(self):
        from ._sorting import sort

        return sort(asarray(list(self._holidays), "M8[D]"))

    def valid(self, d):
        return d != NAT and self._mask[(d + 3) % 7] and d not in self._holidays

    def count(self, a, b):
        if a == NAT or b == NAT:
            raise ValueError("cannot count business days with NaT")
        if a > b:
            return -self.count(b + 1, a + 1)
        weeks, tail = divmod(b - a, 7)
        return (
            weeks * sum(self._mask)
            + sum(self._mask[(a + i + 3) % 7] for i in range(tail))
            - sum(a <= d < b for d in self._holidays)
        )

    def offset(self, d, n, roll):
        if not self.valid(d):
            if roll == "nat" or d == NAT and roll != "raise":
                return NAT
            if roll == "raise" or d == NAT:
                raise ValueError("date is not a business day")
            start = d
            step = 1 if roll in ("forward", "following", "modifiedfollowing") else -1
            while not self.valid(d):
                d += step
            if roll.startswith("modified") and rescale(d, "D", "M", True) != rescale(
                start, "D", "M", True
            ):
                d = start
                while not self.valid(d):
                    d -= step
        if not n:
            return d

        # Count whole weeks in constant time and find the first distance
        # containing the requested number of eligible days.
        def elapsed(distance):
            return (
                self.count(d + 1, d + distance + 1)
                if n > 0
                else self.count(d - distance, d)
            )

        low, high = 0, 7 * ((abs(n) + len(self._holidays)) // sum(self._mask) + 1)
        while high - low > 1:
            mid = (low + high) // 2
            if elapsed(mid) < abs(n):
                low = mid
            else:
                high = mid
        return d + high if n > 0 else d - high


_DEFAULT_MASK = object()


def _calendar(mask, holidays, cal):
    if cal is None:
        return busdaycalendar("1111100" if mask is _DEFAULT_MASK else mask, holidays)
    if not isinstance(cal, busdaycalendar):
        raise TypeError("expected a busdaycalendar")
    if mask is not _DEFAULT_MASK or holidays is not None:
        raise ValueError("calendar conflicts with weekmask or holidays")
    return cal


def _apply(fn, values, dt, out):
    arrays = broadcast_arrays(*values)
    result = ndarray(arrays[0].shape, dt)
    for i, row in enumerate(zip(*(_values(a) for a in arrays), strict=True)):
        result._storage[i] = fn(*row)
    return finish(result, out)


def is_busday(dates, weekmask=_DEFAULT_MASK, holidays=None, busdaycal=None, out=None):
    return _apply(
        _calendar(weekmask, holidays, busdaycal).valid, [_days(dates)], bool, out
    )


def busday_count(
    begindates,
    enddates,
    weekmask=_DEFAULT_MASK,
    holidays=None,
    busdaycal=None,
    out=None,
):
    return _apply(
        _calendar(weekmask, holidays, busdaycal).count,
        [_days(begindates), _days(enddates)],
        int,
        out,
    )


def busday_offset(
    dates,
    offsets,
    roll="raise",
    weekmask=_DEFAULT_MASK,
    holidays=None,
    busdaycal=None,
    out=None,
):
    if roll not in (
        "raise",
        "nat",
        "forward",
        "following",
        "backward",
        "preceding",
        "modifiedfollowing",
        "modifiedpreceding",
    ):
        raise ValueError("invalid business day roll")
    cal = _calendar(weekmask, holidays, busdaycal)
    n = asarray(offsets)
    if n.dtype.kind not in "iub":
        raise TypeError("offsets must be integers")
    return _apply(lambda d, k: cal.offset(d, k, roll), [_days(dates), n], "M8[D]", out)


def datetime_as_string(arr, unit=None, timezone="naive", casting="same_kind"):
    arr = asarray(arr)
    if arr.dtype.kind != "M":
        raise TypeError("expected a datetime64 value")
    source = arr.dtype.unit
    use = unpack(source)[0] if unit in (None, "auto") else unit
    if casting == "same_value":
        raise ValueError("same_value is not supported by datetime_as_string")
    if (
        timezone not in ("naive", "UTC")
        and use in ("Y", "M", "W", "D")
        and casting != "unsafe"
    ):
        raise TypeError("cannot apply a timezone to a calendar date")
    if use in ("generic", "W"):
        use = "D"
    widths = dict(zip(UNITS, (22, 25, 28, 28, 32, 35, 38, 42, 45, 48, 51, 54, 57)))
    if use not in widths:
        raise ValueError("invalid time unit")
    if not can_cast(arr, "M8[" + use + "]", casting):
        raise TypeError("cannot cast datetime unit")
    result = ndarray(arr.shape, "U" + str(62 if unit == "auto" else widths[use]))
    for i, d in enumerate(_values(arr)):
        if d == NAT:
            result._storage[i] = "NaT"
            continue
        suffix = ""
        if timezone not in ("naive", "UTC", "local") and isinstance(timezone, str):
            raise ValueError("unknown timezone")
        if timezone == "UTC":
            suffix = "Z"
        elif timezone != "naive":
            import datetime

            utc = datetime.timezone.utc
            stamp = datetime.datetime(1970, 1, 1, tzinfo=utc) + datetime.timedelta(
                seconds=rescale(d, source, "s", True)
            )
            local = stamp.astimezone(None if timezone == "local" else timezone)
            delta = int(local.utcoffset().total_seconds())
            d = rescale(d, source, "as", True) + delta * 10**18
            suffix = local.strftime("%z")
        origin = source if timezone in ("naive", "UTC") else "as"
        text = format_datetime(rescale(d, origin, use, True), use)
        if unit == "auto" and "T" in text:
            if "." in text:
                while text.endswith("000"):
                    text = text[:-3]
                text = text.rstrip(".")
            if text.count(":") == 2 and text.endswith(":00"):
                text = text[:-3]
            if text.endswith("T00:00"):
                text = text[:-6]
        result._storage[i] = text + (suffix if "T" in text else "")
    return result[()]
