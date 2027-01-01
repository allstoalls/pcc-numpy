"""Python scalar kernels and loop selection for array operations."""

from . import _elementary as el
from ._dtype import dtype, promote_types
from ._time import NAT

COMPARISONS = ("equal", "not_equal", "greater", "greater_equal", "less", "less_equal")
LOGICAL = ("logical_and", "logical_or", "logical_xor", "logical_not")
PREDICATES = ("isfinite", "isnan", "isinf", "signbit", "isnat")
BITS = (
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
    "invert",
    "left_shift",
    "right_shift",
    "bitwise_count",
)
TRANSCENDENTAL = tuple(
    """arccos arccosh arcsin arcsinh arctan arctanh cos cosh exp exp2 expm1 log log10
log1p log2 sin sinh sqrt tan tanh rint""".split()
)
REAL = tuple(
    """arctan2 cbrt copysign deg2rad degrees fabs frexp heaviside hypot ldexp logaddexp logaddexp2
modf nextafter rad2deg radians spacing""".split()
)
EXTREMA = ("maximum", "minimum", "fmax", "fmin")
MATRIX = ("matmul", "matvec", "vecmat", "vecdot")


def comparable(a, b):
    """Whether a pair has a typed comparison loop, before any string casts."""
    if a.kind == b.kind or "O" in (a.kind, b.kind):
        return True
    if "m" in (a.kind, b.kind):
        other = a if b.kind == "m" else b
        return other.kind in "biu" and other.char not in "LQ"
    if "M" in (a.kind, b.kind):
        return False
    if a.kind in "SUT" or b.kind in "SUT":
        return a.kind in "UT" and b.kind in "UT"
    return True


def loop_types(name, inputs, common, requested=None):
    """Return the input calculation type and output types for one loop."""
    dt = common if requested is None else dtype(requested)
    if dt.kind == "\0":
        if name in LOGICAL:
            return dtype(bool), (dtype(bool),)
        if name == "multiply":
            x, y = (getattr(t, "_scaling", 1.0) for t in inputs)
            return dt, (type(dt)(x * y),)
        if name in ("add", "hypot"):
            return dt, (dt,)
        raise TypeError(f"ufunc '{name}' did not contain a loop for {dt}")
    if (
        dt.kind == "O"
        and len(inputs) == 1
        and name not in PREDICATES + ("spacing", "frexp", "modf")
    ):
        return dt, (dt,)
    if name in COMPARISONS and not comparable(*inputs):
        raise TypeError("incompatible comparison operands")
    if name in ("isfinite", "isinf", "isnan") and common.kind == "O":
        raise TypeError(f"ufunc '{name}' not supported for the input types")
    if name in LOGICAL and dt.kind in "bO":
        return dt, (dt,)
    if name in COMPARISONS + LOGICAL + PREDICATES:
        if requested is not None and dt.kind == "O" and name in COMPARISONS:
            return dt, (dt,)
        if requested is not None and dt.kind != "b":
            raise TypeError(
                "No loop matching the specified signature and casting was found"
            )
        if name == "isnat" and common.kind not in "mM":
            raise TypeError("isnat requires a datetime or timedelta")
        if name == "signbit" and common.kind not in "biuf":
            raise TypeError("signbit requires a real number")
        return common, (dtype(bool),)
    if dt.kind in "mM":
        kinds = "".join(t.kind for t in inputs)
        if name == "subtract" and kinds == "MM":
            return dt, (dtype("m8[" + dt.unit + "]"),)
        if name in EXTREMA and comparable(*inputs):
            return dt, (dt,)
        if name in ("positive", "negative", "absolute", "sign") and kinds == "m":
            return dt, (dt,)
        if name in ("add", "subtract"):
            if (
                kinds[0] in "mM"
                and kinds[1] in "mbiu"
                or name == "add"
                and kinds[1] in "mM"
                and kinds[0] in "mbiu"
                or kinds[1] == "m"
                and kinds[0] in "biu"
            ):
                return dt, (dt,)
        if kinds == "mm":
            if name == "divide":
                return dt, (dtype(float),)
            if name == "divmod":
                return dt, (dtype("int64"), dt)
            if name == "floor_divide":
                return dt, (dtype("int64"),)
            if name == "remainder":
                return dt, (dt,)
        if (
            name in ("divide", "floor_divide", "multiply")
            and kinds[0] == "m"
            and kinds[1] in "biuf"
            or name == "multiply"
            and kinds[1] == "m"
            and kinds[0] in "biuf"
        ):
            return dt, (dt,)
        raise TypeError(f"ufunc '{name}' cannot use operands with types {inputs}")
    if (
        dt.kind in "SUT"
        and name in EXTREMA
        and any(t.kind not in "SUT" for t in inputs)
    ):
        raise TypeError(f"{name} has no loop for mixed strings and numbers")
    if dt.kind in "SUVT" and not (dt.kind in "SUT" and name in ("add",) + EXTREMA):
        raise TypeError(f"ufunc '{name}' not supported for the input types: {dt}")
    if name in BITS + ("gcd", "lcm") and dt.kind not in "biuO":
        raise TypeError(f"{name} requires integer inputs")
    if (
        name in ("positive", "negative", "subtract", "sign", "gcd", "lcm")
        and dt.kind == "b"
    ):
        raise TypeError(f"{name} does not support booleans")
    if name == "bitwise_count":
        return dt, (dtype("B"),)
    if name == "add" and dt.kind in "US":
        return dt, (
            dtype(
                dt.kind
                + str(sum(t.itemsize for t in inputs) // (4 if dt.kind == "U" else 1))
            ),
        )
    if name == "absolute" and dt.kind == "c":
        return dt, (dt.component,)
    if dt.kind == "c" and name in REAL + (
        "floor",
        "ceil",
        "trunc",
        "floor_divide",
        "remainder",
        "fmod",
        "divmod",
    ):
        raise TypeError(f"{name} does not support complex numbers")
    if name == "float_power":
        if dt.char not in "gG":
            dt = dtype(complex if dt.kind == "c" else float)
    elif name == "divide" and dt.kind in "biu":
        dt = dtype(float)
    elif name in TRANSCENDENTAL + REAL:
        if name == "ldexp":
            if inputs[1].kind not in "biu" or inputs[1].char in "LQ":
                raise TypeError("ldexp needs a signed integer exponent")
            dt = inputs[0] if requested is None else dt
        if dt.kind in "biu":
            # Resolve floating loops from both inputs before signed/unsigned
            # integer promotion can widen the intermediate dtype.
            if len(inputs) == 2 and name != "ldexp":
                dt = promote_types(
                    promote_types(inputs[0], "e"), promote_types(inputs[1], "e")
                )
            else:
                dt = promote_types(dt, "e")
    elif dt.kind == "b" and name in (
        "square",
        "reciprocal",
        "conjugate",
        "floor_divide",
        "divmod",
        "remainder",
        "fmod",
        "power",
        "left_shift",
        "right_shift",
    ):
        dt = dtype("b")
    if requested is not None and dt != dtype(requested):
        raise TypeError("no loop matches the requested dtype")
    if name == "frexp":
        return dt, (dt, dtype("i"))
    if name in ("divmod", "modf"):
        return dt, (dt, dt)
    return dt, (dt,)


def _ordered(value):
    if isinstance(value, complex):
        return (value.real, value.imag)
    return value


def _multiply(x, y):
    # CPython recovers infinities in some indeterminate complex products.
    # NumPy evaluates each component separately using IEEE arithmetic.
    if (
        type(x) is complex
        and type(y) is complex
        and (not el.finite(x) or not el.finite(y))
    ):
        return complex(
            x.real * y.real - x.imag * y.imag, x.real * y.imag + x.imag * y.real
        )
    return x * y


def _divide(x, y, flags):
    if y:
        return x / y
    if isinstance(x, complex):

        def part(z):
            if z != z:
                return z
            if z == 0:
                flags.add("invalid")
                return el.nan
            flags.add("divide")
            return el.copysign(el.inf, z)

        return complex(part(x.real), part(x.imag))
    if x != x:
        return x
    if x == 0:
        flags.add("invalid")
        return el.nan
    if abs(x) != el.inf:
        flags.add("divide")
    return -el.inf if el.signbit(x) != el.signbit(y) else el.inf


def _round(x, name):
    if not el.finite(x) or not isinstance(x, float):
        return x
    v = int(x)
    if name == "ceil":
        v += v < x
    elif name == "floor":
        v -= v > x
    elif name == "rint":
        v = round(x)
    return float(v) if v else el.copysign(0.0, x)


def compute(name, x, y, dt, flags):
    if name == "_ones_like":
        return 1
    if dt.kind == "O" and name in TRANSCENDENTAL + (
        "cbrt",
        "deg2rad",
        "degrees",
        "fabs",
        "rad2deg",
        "radians",
    ):
        method = getattr(x, name, None)
        if not callable(method):
            raise TypeError(
                f"loop of ufunc does not support argument 0 of type {type(x).__name__} which has no callable {name} method"
            )
        return method()
    if dt.kind == "T":
        missing = dt.matches_na(x) or (name not in PREDICATES and dt.matches_na(y))
        if name == "isnan":
            return missing and dt.nan_like()
        if missing and not isinstance(dt.na_object, str):
            if name in ("equal", "not_equal"):
                same = dt.matches_na(x) and dt.matches_na(y) and not dt.nan_like()
                return same if name == "equal" else not same
            if dt.nan_like():
                if name in COMPARISONS:
                    return False
                return dt.na_object
            raise ValueError("Cannot operate on a null that is not a nan-like value")
    if name == "isnat":
        return x == NAT
    if dt.kind in "mM" and (x == NAT or y == NAT):
        if name in COMPARISONS + ("isfinite", "isinf", "isnan"):
            return name in ("not_equal", "isnan")
        if name in ("fmax", "fmin"):
            return y if x == NAT else x
        return NAT
    if name in ("add", "subtract"):
        result = x + y if name == "add" else x - y
        if dt.kind in "fc" and result != result and x == x and y == y:
            flags.add("invalid")
        return result
    if name == "multiply":
        result = _multiply(x, y)
        if dt.kind in "fc" and result != result and x == x and y == y:
            flags.add("invalid")
        return result
    if name == "square":
        return _multiply(x, x)
    if name == "positive":
        return +x
    if name == "negative":
        return -x
    if name in ("absolute", "fabs"):
        return el.hypot(x.real, x.imag) if isinstance(x, complex) else abs(x)
    if name == "conjugate":
        return x.conjugate()
    if name == "divide":
        if dt.kind in "fc" and abs(x) == abs(y) == el.inf:
            flags.add("invalid")
        return _divide(x, y, flags)
    if name == "reciprocal":
        if dt.kind in "iu":
            if not x:
                flags.add("divide")
                return (
                    -(1 << (dt.itemsize * 8 - 1))
                    if dt.kind == "i" and dt.itemsize >= 4
                    else 0
                )
            return x if abs(x) == 1 else 0
        return _divide(1.0, x, flags)
    if name in ("power", "float_power"):
        if dt.kind in "iu":
            if y < 0:
                raise ValueError("integers to negative integer powers are not allowed")
            return pow(x, y, 1 << (8 * dt.itemsize))
        if dt.kind == "c" and not y.imag and 0 <= y.real <= 100 and y.real.is_integer():
            # Avoid Python complex power raising OverflowError on infinity.
            n = int(y.real)
            if not n:
                return 1 + 0j
            result = x
            for digit in bin(n)[3:]:
                result = _multiply(result, result)
                if digit == "1":
                    result = _multiply(result, x)
            if x == x and result != result:
                flags.add("invalid")
            return result
        if not x and dt.kind == "c":
            if y.real > 0:
                return 0j
            flags.add("invalid")
            return complex(el.nan, el.nan)
        if not x and y.real < 0:
            return _divide(1.0, 0.0, flags)
        if isinstance(x, float) and x < 0 and el.finite(y) and not y.is_integer():
            flags.add("invalid")
            return el.nan
        try:
            return x**y
        except OverflowError:
            flags.add("over")
            return el.inf
    if name in ("floor_divide", "remainder", "divmod", "fmod"):
        if dt.kind == "f" and (x != x or y != y):
            return (el.nan, el.nan) if name == "divmod" else el.nan
        if dt.kind == "f" and abs(x) == el.inf and y:
            flags.add("invalid")
            return (el.nan, el.nan) if name == "divmod" else el.nan
        if y == 0:
            if dt.kind in "biu":
                flags.add("divide")
                q, r = 0, 0
            else:
                if name in ("floor_divide", "divmod"):
                    q = _divide(x, y, flags)
                if name != "floor_divide":
                    flags.add("invalid")
                r = el.nan
        elif dt.kind == "i" and y == -1 and x == -(1 << (8 * dt.itemsize - 1)):
            if name in ("floor_divide", "divmod"):
                flags.add("over")
            q, r = x, 0
        else:
            q, r = divmod(x, y)
            if (
                dt.kind == "f"
                and name in ("floor_divide", "divmod")
                and abs(q) == el.inf
                and abs(x) != el.inf
            ):
                flags.update(("over", "invalid"))
        if name == "divmod":
            return q, r
        if name == "floor_divide":
            return q
        if name == "fmod" and y:
            return (
                el.copysign(abs(x) % abs(y), x)
                if dt.kind == "f"
                else (-1 if x < 0 else 1) * (abs(x) % abs(y))
            )
        return r
    if name == "equal":
        return x == y
    if name == "not_equal":
        return x != y
    if name in COMPARISONS:
        if x != x or y != y:
            return False
        a, b = _ordered(x), _ordered(y)
        if name == "less":
            return a < b
        if name == "less_equal":
            return a <= b
        if name == "greater":
            return a > b
        return a >= b
    if name in EXTREMA:
        if dt.kind == "O":
            if name in ("maximum", "fmax"):
                return x if x >= y else y
            return x if x <= y else y
        if x != x:
            return y if name.startswith("f") else x
        if y != y:
            return x if name.startswith("f") else y
        a, b = _ordered(x), _ordered(y)
        if name in ("fmax", "maximum"):
            return x if a > b else y
        return x if a < b else y
    if name == "logical_not":
        return not x
    if name == "logical_and":
        return (x and y) if dt.kind == "O" else bool(x and y)
    if name == "logical_or":
        return (x or y) if dt.kind == "O" else bool(x or y)
    if name == "logical_xor":
        if dt.kind == "O":
            return x.logical_xor(y)
        return bool(x) != bool(y)
    if name == "isnan":
        return x != x
    if name == "isfinite":
        return el.finite(x.real) and el.finite(x.imag)
    if name == "isinf":
        return abs(x.real) == el.inf or abs(x.imag) == el.inf
    if name == "bitwise_and":
        return x & y
    if name == "bitwise_or":
        return x | y
    if name == "bitwise_xor":
        return x ^ y
    if name == "invert":
        return not x if dt.kind == "b" else ~x
    if name == "bitwise_count":
        return int(x).bit_count()
    if name in ("left_shift", "right_shift"):
        if y < 0 or y >= 8 * dt.itemsize:
            return -1 if name == "right_shift" and x < 0 else 0
        return x << y if name == "left_shift" else x >> y
    if name in ("gcd", "lcm"):
        a, b = abs(x), abs(y)
        if a != a or b != b or a == el.inf or b == el.inf:
            raise ValueError("gcd and lcm require finite arguments")
        while b:
            a, b = b, a % b
        return a if name == "gcd" or not a else abs((x // a) * y)
    if name == "signbit":
        return el.signbit(x)
    if name == "sign":
        if isinstance(x, complex):
            if x != x or abs(x.real) == abs(x.imag) == el.inf:
                return complex(el.nan, el.nan)
            if abs(x.real) == el.inf:
                return complex(el.copysign(1, x.real), 0)
            if abs(x.imag) == el.inf:
                return complex(0, el.copysign(1, x.imag))
            return x / el.hypot(x.real, x.imag) if x else 0j
        if x != x:
            if dt.kind == "O":
                raise TypeError("unorderable types for sign")
            return x
        return int(x > 0) - int(x < 0)
    if name in ("ceil", "floor", "rint", "trunc"):
        if dt.kind == "O" and name != "rint":
            method = getattr(type(x), "__" + name + "__", None)
            if method is not None:
                return method(x)
            if name == "trunc":
                raise TypeError("object does not define __trunc__")
            return int(_round(float(x), name))
        if isinstance(x, complex):
            return complex(_round(x.real, name), _round(x.imag, name))
        return _round(x, name)
    if name == "modf":
        whole = _round(x, "trunc")
        return el.copysign(x - whole, x) if abs(x) != el.inf else el.copysign(
            0.0, x
        ), whole
    if name == "frexp":
        return el.frexp(x)
    if name == "ldexp":
        if dt.itemsize == 16:
            from . import _extended

            if isinstance(x, _extended.WideFloat):
                n, d = x.as_integer_ratio()
                power = max(-33000, min(33000, int(y)))
                return _extended.decode(
                    _extended._pack(
                        n << max(0, power), d << max(0, -power), _extended.MANTISSA
                    )
                )
        return el.ldexp(x, int(y))
    if name == "copysign":
        return el.copysign(x, y)
    if name in ("spacing", "nextafter"):
        if name == "spacing":
            if not el.finite(x):
                if dt.itemsize == 2:
                    flags.add("invalid")
                return el.nan
            # Half spacing always advances toward positive infinity.
            y = -el.inf if x < 0 and dt.itemsize != 2 else el.inf
        adjacent = el.nextafter(x, y, dt.itemsize)
        if el.finite(x) and abs(adjacent) == el.inf:
            flags.add("over")
        return adjacent - x if name == "spacing" else adjacent
    if name == "arctan2":
        return el.atan2(x, y)
    if name == "hypot":
        return el.hypot(x, y)
    if name == "heaviside":
        return x if x != x else (y if x == 0 else int(x > 0))
    if name in ("logaddexp", "logaddexp2"):
        if x == y:
            return x + (1 if name == "logaddexp2" else el._ln2)
        factor = el._ln2 if name == "logaddexp2" else 1.0
        return max(x, y) + el.log1p(el.exp(-abs(x - y) * factor)) / factor
    value = el.unary(name, x)
    if x == x and value != value:
        flags.add("invalid")
    elif isinstance(x, complex) and not x and name in ("log", "log2", "log10"):
        flags.add("divide")
    elif value in (el.inf, -el.inf) and el.finite(x):
        flags.add("divide" if name.startswith("log") or name == "arctanh" else "over")
    return value
