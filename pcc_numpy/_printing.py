# Adapted from NumPy 2.4.4, numpy/_core/arrayprint.py. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import contextlib
import numbers
import operator
import sys
import warnings
from ._core.printoptions import format_options
from . import _core
from ._array import asarray
from ._storage import rounded
from ._elementary import finite, signbit

np = sys.modules[__package__]


def _shortest(value, width):
    """Significand and base-ten exponent of a positive binary value."""
    from ._extended import _quotient, _pack, WideFloat

    if not value:
        return "0", 0
    if isinstance(value, WideFloat):
        n, d = value.as_integer_ratio()
        # Bound log10 using the bit length, then compare exact integers.
        e = (n.bit_length() - d.bit_length()) * 30103 // 100000
        while n * 10 ** max(0, -e) < d * 10 ** max(0, e):
            e -= 1
        while n * 10 ** max(0, -e - 1) >= d * 10 ** max(0, e + 1):
            e += 1
        for places in range(-e, 38 - e):
            num = n * 10 ** max(0, places)
            den = d * 10 ** max(0, -places)
            closest = _quotient(num, den)
            # At a power of two the two rounding intervals differ.
            for v in (closest, closest + (1 if closest * den < num else -1)):
                if (
                    _pack(
                        v * 10 ** max(0, -places), 10 ** max(0, places), value.precision
                    )
                    == value.bits
                ):
                    return str(v).rstrip("0"), len(str(v)) - places - 1
        raise ArithmeticError("cannot format a finite long double")
    text = repr(value)
    if width in (2, 4):
        for n in range(1, 6 if width == 2 else 10):
            text = format(value, f".{n}g")
            if rounded(float(text), width) == value:
                break
    mantissa, _, power = text.partition("e")
    integer, _, fraction = mantissa.partition(".")
    digits = integer + fraction
    exponent = len(integer) - 1 + int(power or 0)
    return digits.strip("0") or "0", exponent - len(digits) + len(digits.lstrip("0"))


def _check_length(*lengths):
    if any(x is not None and x > 32768 for x in lengths):
        raise RuntimeError("Float formatting result too large")


def _place_decimal(digits, exponent):
    if exponent < 0:
        return "0." + "0" * (-exponent - 1) + digits
    i = exponent + 1
    return digits[:i].ljust(i, "0") + "." + digits[i:]


def scalar_string(value, dt):
    """Use the shortest round-tripping decimal for each real component."""
    width = dt.component.itemsize
    threshold = (
        16 if format_options.get()["legacy"] <= 202 else {2: 3, 4: 6}.get(width, 16)
    )

    def component(x, complex_part=False):
        if not finite(x):
            return str(float(x))
        sign = "-" if signbit(x) else ""
        digits, e = _shortest(abs(x), width)
        if e >= threshold or e < -4:
            return sign + _place_decimal(digits, 0).rstrip(".") + f"e{e:+03d}"
        text = _place_decimal(digits, e)
        if text.endswith("."):
            text = text[:-1] if complex_part else text + "0"
        return sign + text

    if dt.kind == "c":
        im = component(value.imag, True)
        if value.real == 0 and not signbit(value.real):
            return im + "j"
        return (
            "("
            + component(value.real, True)
            + ("" if im.startswith("-") else "+")
            + im
            + "j)"
        )
    return component(value)


def _decimal(x, precision, unique, trim, sign, min_digits, scientific, fractional=True):
    if trim not in ("k", ".", "0", "-"):
        raise ValueError("invalid trim option")
    if precision is None and not unique:
        raise TypeError("precision required when unique is false")
    if precision is not None and precision < 0:
        raise ValueError("negative precision")
    if min_digits is not None and (
        min_digits < 0 or precision is not None and min_digits > precision
    ):
        raise ValueError("invalid minimum digits")
    from ._extended import WideFloat, _quotient

    _check_length(precision, min_digits)
    if not fractional and precision == 0:
        raise ValueError("precision must be positive when fractional=False")
    width = getattr(x, "itemsize", 8)
    x = x.item() if isinstance(x, np.generic) else x
    if not isinstance(x, WideFloat):
        x = float(x)
    prefix = "-" if signbit(x) and x == x else "+" if sign and x == x else ""
    if not finite(x):
        return prefix + ("nan" if x != x else "inf"), 0
    x = abs(x)
    digits, exponent = _shortest(x, width)
    # The precision bounds the number of digits. min_digits can request
    # a more precise representation than the shortest round trip.
    if x and (scientific or not fractional):
        n, d = x.as_integer_ratio()
        if n * 10 ** max(0, -exponent) < d * 10 ** max(0, exponent) and not unique:
            exponent -= 1
    shift = 1 if scientific else exponent + 1 if fractional else 0
    needed = len(digits)
    if min_digits is not None:
        needed = max(needed, min_digits + shift)
    if precision is not None:
        needed = min(needed, precision + shift) if unique else precision + shift
    if not unique or needed != len(digits):
        n, d = x.as_integer_ratio()
        places = needed - exponent - 1
        v = _quotient(n * 10 ** max(0, places), d * 10 ** max(0, -places))
        if v:
            digits = str(v)
            exponent = len(digits) - places - 1
        else:
            digits = "0"
            exponent = 0
    text = _place_decimal(digits, 0 if scientific else exponent)
    if not unique and trim == "k":
        places = (
            precision if scientific or fractional else max(0, precision - exponent - 1)
        )
        head, _, tail = text.partition(".")
        text = head + "." + tail.ljust(places, "0")
    head, _, tail = text.partition(".")
    if unique or trim != "k":
        tail = tail.rstrip("0")
    if unique and min_digits is not None:
        minimum = min_digits if fractional else max(0, min_digits - exponent - 1)
        tail = tail.ljust(minimum, "0")
    if not tail and trim == "0":
        tail = "0"
    return prefix + head + ("." if tail or trim != "-" else "") + tail, exponent


def format_float_positional(
    x,
    precision=None,
    unique=True,
    fractional=True,
    trim="k",
    sign=False,
    pad_left=None,
    pad_right=None,
    min_digits=None,
):
    _check_length(pad_left, pad_right)
    text, _ = _decimal(x, precision, unique, trim, sign, min_digits, False, fractional)
    head, _, tail = text.partition(".")
    return (
        " " * max(0, (pad_left or 0) - len(head))
        + text
        + " " * max(0, (pad_right or 0) - len(tail))
    )


def format_float_scientific(
    x,
    precision=None,
    unique=True,
    trim="k",
    sign=False,
    pad_left=None,
    exp_digits=None,
    min_digits=None,
):
    _check_length(pad_left, exp_digits)
    text, exponent = _decimal(x, precision, unique, trim, sign, min_digits, True)
    text = " " * max(0, (pad_left or 0) - len(text.partition(".")[0])) + text
    if text.strip().lstrip("+-") in ("nan", "inf"):
        return text
    return (
        text
        + "e"
        + ("+" if exponent >= 0 else "-")
        + str(abs(exponent)).zfill(2 if exp_digits is None else exp_digits)
    )


def _floats(data, opts, width, imag=False):
    precision = opts["precision"]
    magnitudes = [abs(v) for v in data if finite(v) and v]
    scientific = bool(magnitudes) and (
        max(magnitudes) >= 1e8
        or not opts["suppress"]
        and (min(magnitudes) < 1e-4 or max(magnitudes) / min(magnitudes) > 1000)
    )
    mode = opts["floatmode"]

    def number(v):
        if v != v:
            return opts["nanstr"]
        sign = (
            "-"
            if signbit(v)
            else "+"
            if imag or opts["sign"] == "+"
            else " "
            if opts["sign"] == " "
            else ""
        )
        if not finite(v):
            return sign + opts["infstr"]
        fn = format_float_scientific if scientific else format_float_positional
        x = abs(v)
        if width == 4:
            x = np.float32(x)
        elif width == 2:
            x = np.float16(x)
        return sign + fn(
            x, None if mode == "unique" else precision, unique=mode != "fixed"
        )

    texts = [number(v) for v in data]
    left = max((len(t.partition(".")[0]) for t in texts), default=0)
    right = max((len(t.partition(".")[2].partition("e")[0]) for t in texts), default=0)

    def render(v):
        text = number(v)
        first, dot, rest = text.partition(".")
        if not dot:
            return text.rjust(left + right + 1 + (4 if scientific else 0))
        tail, e, power = rest.partition("e")
        pad = "0" if scientific or mode in ("fixed", "maxprec_equal") else " "
        return first.rjust(left) + "." + tail.ljust(right, pad) + e + power

    return render


def _formatter(a, opts, values):
    k = a.dtype.kind
    formats = opts.get("formatter") or {}
    group = {
        "i": "int",
        "u": "int",
        "f": "float",
        "c": "complexfloat",
        "b": "bool",
        "U": "numpystr",
        "S": "numpystr",
        "O": "object",
        "M": "datetime",
        "m": "timedelta",
    }.get(k, "void")
    chosen = (
        formats.get(group)
        or formats.get(
            group.replace("float", "") + "_kind" if k == "c" else group + "_kind"
        )
        or formats.get("all")
    )
    if chosen:
        if k in "mM":
            return lambda x: chosen(a.dtype.scalar(x))
        return chosen
    if k == "f":
        return _floats(values, opts, a.itemsize)
    if k == "c":
        real = _floats([v.real for v in values], opts, a.itemsize // 2)
        imag = _floats([v.imag for v in values], opts, a.itemsize // 2, True)
        return lambda v: (
            real(v.real) + (imag(v.imag).rstrip() + "j").ljust(len(imag(v.imag)) + 1)
        )
    if k in "iub":
        sign = opts["sign"] if k != "b" else "-"

        def text(x):
            return str(x) if k == "b" else format(x, sign + "d")

        width = 5 if k == "b" else max(map(lambda v: len(text(v)), values), default=0)
        return lambda x: text(x).rjust(width)
    if k in "mM":
        from ._time import NAT

        def render_time(x):
            if x == NAT:
                return "'NaT'"
            return repr(str(a.dtype.scalar(x))) if k == "M" else str(x)

        width = max((len(render_time(x)) for x in values), default=0)
        return lambda x: render_time(x).rjust(width)
    return repr


def array2string(
    a,
    max_line_width=None,
    precision=None,
    suppress_small=None,
    separator=" ",
    prefix="",
    *,
    formatter=None,
    threshold=None,
    edgeitems=None,
    sign=None,
    floatmode=None,
    suffix="",
    legacy=None,
):
    a = asarray(a)
    if not a.size:
        return "[]"
    opts = get_printoptions()
    opts.update(
        _make_options_dict(
            precision,
            threshold,
            edgeitems,
            max_line_width,
            suppress_small,
            sign=sign,
            formatter=formatter,
            floatmode=floatmode,
            legacy=legacy,
        )
    )
    edge = opts["edgeitems"]
    short = a.size > opts["threshold"]

    def indices(n):
        if short and n > 2 * edge:
            return [*range(edge), None, *range(n - edge, n)]
        return range(n)

    def positions(axis, start):
        if axis == a.ndim:
            yield start
        else:
            for i in indices(a.shape[axis]):
                if i is not None:
                    yield from positions(axis + 1, start + i * a._strides[axis])

    render = _formatter(a, opts, [a._storage[i] for i in positions(0, a._offset)])

    def show(axis, start):
        if axis == a.ndim:
            return render(a._storage[start])
        indent = " " * (len(prefix) + axis + 1)
        remaining = a.ndim - axis - 1
        items = [
            "..." if k is None else show(axis + 1, start + k * a._strides[axis])
            for k in indices(a.shape[axis])
        ]
        if remaining:
            return (
                "[" + (separator.rstrip() + "\n" * remaining + indent).join(items) + "]"
            )
        line = "["
        lines = []
        for item in items:
            if (
                line != "["
                and len(line) + len(separator) + len(item) + len(suffix) + 1
                > opts["linewidth"]
            ):
                lines.append(line + separator.rstrip())
                line = indent + item
            else:
                line += ("" if line == "[" else separator) + item
        return "\n".join(lines + [line + "]"])

    return show(0, a._offset)


def array_str(a, max_line_width=None, precision=None, suppress_small=None):
    if not a.ndim:
        return str(a[()])
    return array2string(a, max_line_width, precision, suppress_small)


def array_repr(arr, max_line_width=None, precision=None, suppress_small=None):
    override = get_printoptions().get("override_repr")
    if override is not None:
        return override(arr)
    prefix = type(arr).__name__ if type(arr).__name__ != "ndarray" else "array"
    body = array2string(
        arr,
        max_line_width,
        precision,
        suppress_small,
        separator=", ",
        prefix=prefix + "(",
        suffix=")",
    )
    ending = ""
    if not arr.size and arr.ndim != 1:
        ending += f", shape={arr.shape}"
    dt = arr.dtype
    if not arr.size or dt.char not in ("l", "d", "D", "?") or not dt.isnative:
        name = (
            repr(dt.descr)
            if dt.names
            else repr(dt.str)
            if dt.kind in "SUMmV" or not dt.isnative
            else dt.name
        )
        ending += ", dtype=" + name
    return prefix + "(" + body + ending + ")"


# numpy/_core/arrayprint.py
def set_printoptions(
    precision=None,
    threshold=None,
    edgeitems=None,
    linewidth=None,
    suppress=None,
    nanstr=None,
    infstr=None,
    formatter=None,
    sign=None,
    floatmode=None,
    *,
    legacy=None,
    override_repr=None,
):
    """Set printing options."""
    _set_printoptions(
        precision,
        threshold,
        edgeitems,
        linewidth,
        suppress,
        nanstr,
        infstr,
        formatter,
        sign,
        floatmode,
        legacy=legacy,
        override_repr=override_repr,
    )


def get_printoptions():
    """Return the current print options."""
    opts = format_options.get().copy()
    opts["legacy"] = {
        113: "1.13",
        121: "1.21",
        125: "1.25",
        201: "2.1",
        202: "2.2",
        sys.maxsize: False,
    }[opts["legacy"]]
    return opts


def _set_printoptions(
    precision=None,
    threshold=None,
    edgeitems=None,
    linewidth=None,
    suppress=None,
    nanstr=None,
    infstr=None,
    formatter=None,
    sign=None,
    floatmode=None,
    *,
    legacy=None,
    override_repr=None,
):
    new_opt = _make_options_dict(
        precision,
        threshold,
        edgeitems,
        linewidth,
        suppress,
        nanstr,
        infstr,
        sign,
        formatter,
        floatmode,
        legacy,
    )
    new_opt["formatter"] = formatter
    new_opt["override_repr"] = override_repr
    updated_opt = format_options.get() | new_opt
    updated_opt.update(new_opt)
    if updated_opt["legacy"] == 113:
        updated_opt["sign"] = "-"
    return format_options.set(updated_opt)


def _make_options_dict(
    precision=None,
    threshold=None,
    edgeitems=None,
    linewidth=None,
    suppress=None,
    nanstr=None,
    infstr=None,
    sign=None,
    formatter=None,
    floatmode=None,
    legacy=None,
    override_repr=None,
):
    """Collect and validate explicit printing options."""
    options = {k: v for k, v in list(locals().items()) if v is not None}
    if suppress is not None:
        options["suppress"] = bool(suppress)
    modes = ["fixed", "unique", "maxprec", "maxprec_equal"]
    if floatmode not in modes + [None]:
        raise ValueError(
            "floatmode option must be one of " + ", ".join((f'"{m}"' for m in modes))
        )
    if sign not in [None, "-", "+", " "]:
        raise ValueError("sign option must be one of ' ', '+', or '-'")
    if legacy is False:
        options["legacy"] = sys.maxsize
    elif legacy == False:
        warnings.warn(
            f"Passing `legacy={legacy!r}` is deprecated.", FutureWarning, stacklevel=3
        )
        options["legacy"] = sys.maxsize
    elif legacy == "1.13":
        options["legacy"] = 113
    elif legacy == "1.21":
        options["legacy"] = 121
    elif legacy == "1.25":
        options["legacy"] = 125
    elif legacy == "2.1":
        options["legacy"] = 201
    elif legacy == "2.2":
        options["legacy"] = 202
    elif legacy is None:
        pass
    else:
        warnings.warn(
            "legacy printing option can currently only be '1.13', '1.21', '1.25', '2.1', '2.2' or `False`",
            stacklevel=3,
        )
    if threshold is not None:
        if not isinstance(threshold, numbers.Number):
            raise TypeError("threshold must be numeric")
        if np.isnan(threshold):
            raise ValueError(
                "threshold must be non-NAN, try sys.maxsize for untruncated representation"
            )
    if precision is not None:
        try:
            options["precision"] = operator.index(precision)
        except TypeError as e:
            raise TypeError("precision must be an integer") from e
    return options


@contextlib.contextmanager
def printoptions(*args, **kwargs):
    """Context manager for setting print options."""
    token = _set_printoptions(*args, **kwargs)
    try:
        yield get_printoptions()
    finally:
        format_options.reset(token)


# The public context manager shares the name of the internal state module.
_core.printoptions = printoptions
