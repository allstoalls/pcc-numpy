"""Scalar values keep their declared width when passed back into a ufunc."""


def _legacy():
    from ._core.printoptions import format_options

    return format_options.get()["legacy"]


class generic:
    def __array__(self, dtype=None, copy=None):
        from ._array import asarray

        return asarray(self, dtype, copy=copy)

    def __class_getitem__(cls, key):
        from types import GenericAlias
        from ._time import datetime64

        if cls not in (
            number,
            integer,
            inexact,
            unsignedinteger,
            signedinteger,
            floating,
            complexfloating,
            bool_,
            datetime64,
        ):
            raise TypeError(f"type {cls.__name__} is not subscriptable")
        count = len(key) if isinstance(key, tuple) else 1
        if not count:
            raise TypeError(f"Too few arguments for {cls.__name__}")
        if count > (2 if cls is complexfloating else 1):
            raise TypeError(f"Too many arguments for {cls.__name__}")
        return GenericAlias(cls, key)

    def __array_wrap__(self, obj, context=None, return_scalar=None, /):
        return obj[()] if return_scalar is not False and not obj.ndim else obj

    def to_device(self, device, /, *, stream=None):
        if device != "cpu" or stream is not None:
            raise ValueError("only CPU without a stream is supported")
        return self

    def __copy__(self, /):
        return self

    def __deepcopy__(self, memo, /):
        return self

    def __array_namespace__(self, /, *, api_version=None):
        from ._array_methods import ArrayMethods

        return ArrayMethods.__array_namespace__(self, api_version=api_version)

    @property
    def dtype(self):
        from ._dtype import dtype

        return dtype(type(self))

    @property
    def shape(self):
        return ()

    @property
    def ndim(self):
        return 0

    @property
    def size(self):
        return 1

    @property
    def T(self):
        return self

    @property
    def base(self):
        return None

    @property
    def device(self):
        return "cpu"

    @property
    def nbytes(self):
        return self.itemsize

    @property
    def strides(self):
        return ()

    @property
    def real(self):
        return float64(complex(self).real) if isinstance(self, complex) else self

    @property
    def imag(self):
        return (
            float64(complex(self).imag)
            if isinstance(self, complex)
            else self.dtype.component.scalar(0)
        )

    def _array_view(self):
        from ._array import asarray

        a = asarray(self)
        a.setflags(write=False)
        return a

    @property
    def flat(self):
        return self._array_view().flat

    @property
    def flags(self):
        return self._array_view().flags

    @property
    def data(self):
        return self._array_view().data

    @property
    def itemsize(self):
        return self.dtype.itemsize

    def item(self, /, *args):
        if args:
            return self._array_view().item(*args)
        return self.dtype.convert(self)

    def tolist(self, /):
        return self.item()

    def astype(self, /, dtype, order="K", casting="unsafe", subok=True, copy=True):
        return self._array_view().astype(dtype, order, casting, subok, copy)[()]

    def __getitem__(self, key):
        if key == ():
            return self
        from ._array import asarray

        return asarray(self)[key]


class number(generic):
    pass


class integer(number):
    def bit_count(self, /):
        return int(self).bit_count()

    def is_integer(self, /):
        return True


class signedinteger(integer):
    pass


class unsignedinteger(integer):
    pass


class inexact(number):
    pass


class floating(inexact):
    def is_integer(self, /):
        try:
            return self.as_integer_ratio()[1] == 1
        except (OverflowError, ValueError):
            return False

    def as_integer_ratio(self, /):
        return self.item().as_integer_ratio()


class complexfloating(inexact):
    def _order(self, other, operation):
        if isinstance(other, generic):
            other = other.item()
        if not isinstance(other, (int, float, complex)):
            return NotImplemented
        left, right = complex(self), complex(other)
        if left != left or right != right:
            return False
        return operation((left.real, left.imag), (right.real, right.imag))

    def __lt__(self, other):
        return self._order(other, tuple.__lt__)

    def __le__(self, other):
        return self._order(other, tuple.__le__)

    def __ge__(self, other):
        return self._order(other, tuple.__ge__)

    def __gt__(self, other):
        return self._order(other, tuple.__gt__)


class flexible(generic):
    pass


class character(flexible):
    def __radd__(self, other):
        return NotImplemented


class _Value:
    """Scalar types that are distinct from Python int, float and complex."""

    def __new__(cls, value=0):
        if (
            isinstance(value, (tuple, list))
            or getattr(value, "ndim", 0)
            and hasattr(value, "_storage")
        ):
            from ._array import array

            return array(value, dtype=cls)
        from ._dtype import dtype

        obj = object.__new__(cls)
        obj._value = dtype(cls).convert(value)
        return obj

    def item(self):
        return self._value

    def __int__(self):
        return int(self._value)

    def __float__(self):
        return float(self._value)

    def __complex__(self):
        return complex(self._value)

    def __bool__(self):
        return bool(self._value)

    def __str__(self):
        if isinstance(self, inexact):
            from ._printing import scalar_string

            return scalar_string(self._value, self.dtype)
        return str(self._value)

    def __repr__(self):
        if type(self).__module__ != __name__:
            return f"{type(self).__name__}({self._value!r})"
        if isinstance(self, bool_):
            return str(self) if _legacy() <= 125 else f"np.{self}_"
        text = str(self)
        if _legacy() <= 125:
            return text
        value = text.strip("()")
        if isinstance(self, (longdouble, clongdouble)):
            value = repr(value)
        return f"np.{type(self).__name__}({value})"

    def __format__(self, spec):
        return format(self._value, spec)

    def __hash__(self):
        return hash(self._value)

    @property
    def real(self):
        return self.dtype.component.scalar(self._value.real)

    @property
    def imag(self):
        return self.dtype.component.scalar(self._value.imag)

    def __add__(self, other):
        from ._ops import add

        return add(self, other)

    def __radd__(self, other):
        from ._ops import add

        return add(other, self)

    def __sub__(self, other):
        from ._ops import subtract

        return subtract(self, other)

    def __rsub__(self, other):
        from ._ops import subtract

        return subtract(other, self)

    def __mul__(self, other):
        from ._ops import multiply

        return multiply(self, other)

    def __rmul__(self, other):
        from ._ops import multiply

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

    def __pow__(self, other):
        from ._ops import power

        return power(self, other)

    def __rpow__(self, other):
        from ._ops import power

        return power(other, self)

    def __and__(self, other):
        from ._ops import bitwise_and

        return bitwise_and(self, other)

    def __rand__(self, other):
        from ._ops import bitwise_and

        return bitwise_and(other, self)

    def __or__(self, other):
        from ._ops import bitwise_or

        return bitwise_or(self, other)

    def __ror__(self, other):
        from ._ops import bitwise_or

        return bitwise_or(other, self)

    def __xor__(self, other):
        from ._ops import bitwise_xor

        return bitwise_xor(self, other)

    def __rxor__(self, other):
        from ._ops import bitwise_xor

        return bitwise_xor(other, self)

    def __lshift__(self, other):
        from ._ops import left_shift

        return left_shift(self, other)

    def __rlshift__(self, other):
        from ._ops import left_shift

        return left_shift(other, self)

    def __rshift__(self, other):
        from ._ops import right_shift

        return right_shift(self, other)

    def __rrshift__(self, other):
        from ._ops import right_shift

        return right_shift(other, self)

    def __eq__(self, other):
        return self._value == (other._value if isinstance(other, _Value) else other)

    def __ne__(self, other):
        return self._value != (other._value if isinstance(other, _Value) else other)

    def __lt__(self, other):
        if isinstance(self, complexfloating):
            return complexfloating.__lt__(self, other)
        return self._value < (other._value if isinstance(other, _Value) else other)

    def __gt__(self, other):
        if isinstance(self, complexfloating):
            return complexfloating.__gt__(self, other)
        return self._value > (other._value if isinstance(other, _Value) else other)

    def __le__(self, other):
        if isinstance(self, complexfloating):
            return complexfloating.__le__(self, other)
        return self._value <= (other._value if isinstance(other, _Value) else other)

    def __ge__(self, other):
        if isinstance(self, complexfloating):
            return complexfloating.__ge__(self, other)
        return self._value >= (other._value if isinstance(other, _Value) else other)

    def __neg__(self):
        from ._ops import negative

        return negative(self)

    def __pos__(self):
        from ._ops import positive

        return positive(self)

    def __abs__(self):
        from ._ops import absolute

        return absolute(self)

    def __invert__(self):
        from ._ops import invert

        return invert(self)

    def conj(self):
        from ._ops import conjugate

        return conjugate(self)

    def conjugate(self):
        from ._ops import conjugate

        return conjugate(self)


class _IntValue(_Value):
    def __repr__(self):
        from ._core.printoptions import format_options

        if type(self).__module__ != __name__:
            return super().__repr__()
        if format_options.get()["legacy"] <= 125:
            return str(self)
        name = {longlong: "int64", ulonglong: "uint64"}.get(
            type(self), type(self).__name__
        )
        return f"np.{name}({self._value})"

    # Python integers compare exactly even beyond the fixed-width range.
    def _comparison(self, other, method):
        if isinstance(other, _Value):
            other = other.item()
        if not isinstance(other, Number):
            return NotImplemented
        return bool_(method(self._value, other))

    def __eq__(self, other):
        import operator

        return self._comparison(other, operator.eq)

    def __ne__(self, other):
        import operator

        return self._comparison(other, operator.ne)

    def __le__(self, other):
        import operator

        return self._comparison(other, operator.le)

    def __lt__(self, other):
        import operator

        return self._comparison(other, operator.lt)

    def __ge__(self, other):
        import operator

        return self._comparison(other, operator.ge)

    def __gt__(self, other):
        import operator

        return self._comparison(other, operator.gt)

    __hash__ = _Value.__hash__

    def __index__(self):
        return self._value


class bool_(_Value, generic):
    _instances = {}

    def __new__(cls, value=False):
        if cls is not bool_ or isinstance(value, (list, tuple)):
            return super().__new__(cls, value)
        flag = bool(value)
        if flag not in cls._instances:
            cls._instances[flag] = super().__new__(cls, flag)
        return cls._instances[flag]

    def __eq__(self, other):
        if isinstance(other, (list, tuple)):
            from ._ops import equal

            return equal(self, other)
        return super().__eq__(other)

    __hash__ = _Value.__hash__


class int8(_IntValue, signedinteger):
    pass


class int16(_IntValue, signedinteger):
    pass


class int32(_IntValue, signedinteger):
    pass


class int64(_IntValue, signedinteger):
    """Signed int64 scalar in the interval [-2**63, 2**63)."""

    pass


class uint8(_IntValue, unsignedinteger):
    pass


class uint16(_IntValue, unsignedinteger):
    pass


class uint32(_IntValue, unsignedinteger):
    pass


class uint64(_IntValue, unsignedinteger):
    pass


class longlong(_IntValue, signedinteger):
    pass


class ulonglong(_IntValue, unsignedinteger):
    pass


class float16(_Value, floating):
    pass


class float32(_Value, floating):
    pass


_UNSET = object()


def _complex_parts(value, imag):
    if imag is _UNSET:
        return value
    if isinstance(value, (complex, complexfloating)) or isinstance(
        imag, (complex, complexfloating)
    ):
        raise TypeError("real and imaginary parts must be real numbers")
    return complex(float(value), float(imag))


class complex64(_Value, complexfloating):
    def __new__(cls, value=0, imag=_UNSET):
        return super().__new__(cls, _complex_parts(value, imag))


class float64(floating, float):
    def __str__(self):
        if _legacy() <= 113:
            text = format(float(self), ".12g")
            return text + ".0" if text.lstrip("-").isdigit() else text
        return repr(float(self))

    def __repr__(self):
        if _legacy() <= 125:
            return repr(float(self))
        return f"np.float64({self!s})"

    def __new__(cls, value=0):
        if (
            isinstance(value, (tuple, list))
            or getattr(value, "ndim", 0)
            and hasattr(value, "_storage")
        ):
            from ._array import array

            return array(value, dtype=cls)
        return float.__new__(cls, value)


class complex128(complexfloating, complex):
    def __str__(self):
        value = complex(self)
        if _legacy() <= 113:
            import math

            text = format(value, ".12g")
            if not math.isfinite(value.imag):
                text = text[:-1] + "*j"
            if value.real or math.copysign(1.0, value.real) < 0:
                return f"({text})"
            return text.split("+", 1)[-1] if value.imag >= 0 else text[1:]
        return str(value)

    def __repr__(self):
        text = repr(complex(self))
        return text if _legacy() <= 125 else f"np.complex128({text.strip('()')})"

    def __pow__(self, other):
        from ._ops import power

        return power(self, other)

    def __rpow__(self, other):
        from ._ops import power

        return power(other, self)

    def __new__(cls, value=0, imag=_UNSET):
        value = _complex_parts(value, imag)
        if (
            isinstance(value, (tuple, list))
            or getattr(value, "ndim", 0)
            and hasattr(value, "_storage")
        ):
            from ._array import array

            return array(value, dtype=cls)
        if isinstance(value, bytes):
            value = value.decode("ascii")
        return complex.__new__(cls, value)


def _native_arithmetic(method):
    # Python float and complex drop subclasses in scalar arithmetic.
    # Preserve the declared width while allowing reflected array operations.
    def calculate(self, other):
        value = method(self, other)
        if type(value) is float:
            return float64(value)
        if type(value) is complex:
            return complex128(value)
        return value

    return calculate


for _scalar, _builtin in ((float64, float), (complex128, complex)):
    for _op in ("add", "sub", "mul", "truediv", "radd", "rsub", "rmul", "rtruediv"):
        _name = "__" + _op + "__"
        setattr(_scalar, _name, _native_arithmetic(getattr(_builtin, _name)))


class str_(str, character):
    def __repr__(self):
        text = str.__repr__(self)
        return text if _legacy() <= 125 else f"np.str_({text})"

    def __add__(self, other):
        from ._array import ndarray

        if isinstance(other, ndarray):
            from ._ops import add

            return add(self, other)
        return str.__add__(self, other)

    def __new__(cls, value="", /, *args, **kwargs):
        return str.__new__(cls, value, *args, **kwargs)

    @property
    def dtype(self):
        from ._dtype import dtype

        return dtype("U" + str(len(self)))


class bytes_(bytes, character):
    def __repr__(self):
        text = bytes.__repr__(self)
        return text if _legacy() <= 125 else f"np.bytes_({text})"

    def __new__(cls, value=b"", /, *args, **kw):
        if not args and not kw and isinstance(value, (str, int, float, complex)):
            value = str(value).encode("ascii")
        return bytes.__new__(cls, value, *args, **kw)

    @property
    def dtype(self):
        from ._dtype import dtype

        return dtype("S" + str(len(self)))


class void(bytes, flexible):
    def __str__(self):
        if self.dtype.fields is not None:
            from ._printing import _void_scalar_to_string

            return _void_scalar_to_string(self, is_repr=False)
        return "b'" + "".join(f"\\x{b:02X}" for b in bytes(self)) + "'"

    def __repr__(self):
        if self.dtype.fields is not None:
            from ._printing import _void_scalar_to_string

            return _void_scalar_to_string(self)
        prefix = "" if _legacy() <= 125 else "np."
        return f"{prefix}void({self!s})"

    def __iter__(self):
        if self.dtype.fields is None:
            return iter(bytes(self))
        return (self[name] for name in self.dtype.names)

    def __new__(cls, value, dtype=None):
        from ._dtype import dtype as descriptor
        from ._array import ndarray, array

        if isinstance(value, memoryview):
            return array([bytes([x]) for x in value.cast("B")], dtype or "V1")
        if dtype is None:
            if isinstance(value, ndarray) and value.ndim:
                return value.view("V" + str(value.itemsize))
            if isinstance(value, ndarray):
                raw = bytes(int(value)) if value.dtype.kind in "iu" else value.tobytes()
            else:
                raw = bytes(value)
            dt = descriptor("V" + str(len(raw)))
        else:
            dt = descriptor(dtype)
            if dt.kind != "V" or dt.subdtype:
                raise TypeError(
                    f"void: descr must be a `void` dtype, got {dt.subdtype or dt}"
                )
            if dt.hasobject:
                scalar = bytes.__new__(cls)
                scalar._dtype = dt
                scalar._values = dt.convert(value)
                return scalar
            if dt.fields is not None:
                rec = ndarray((), dt)
                rec[()] = value.item() if isinstance(value, ndarray) else value
                raw = rec.tobytes()
            else:
                raw = bytes(value)[: dt.itemsize].ljust(dt.itemsize, b"\0")
        scalar = bytes.__new__(cls, raw)
        scalar._dtype = dt
        return scalar

    @property
    def dtype(self):
        return self._dtype

    @classmethod
    def _from_view(cls, view):
        value = bytes.__new__(cls, b"" if view.dtype.hasobject else view.tobytes())
        value._dtype = view.dtype
        value._view = view
        return value

    def _array_view(self):
        if hasattr(self, "_view"):
            return self._view
        return super()._array_view()

    def item(self):
        if hasattr(self, "_view"):
            return self._view.item()
        if self.dtype.hasobject:
            return self._values
        if self.dtype.fields is None:
            return bytes(self)
        from ._storage import Buffer

        return Buffer(self.dtype, 1, bytes(self))[0]

    def __getitem__(self, key):
        if self.dtype.fields is None:
            return super().__getitem__(key)
        if hasattr(self, "_view"):
            field = self._view[key if isinstance(key, str) else self.dtype.names[key]]
            return field if field.ndim else field[()]
        name = key if isinstance(key, str) else self.dtype.names[key]
        field = self._array_view()[name]
        return field if field.ndim else field[()]

    def __setitem__(self, key, value):
        if not hasattr(self, "_view"):
            raise TypeError("scalar does not reference writable record storage")
        self._view[key if isinstance(key, str) else self.dtype.names[key]] = value

    def __bytes__(self):
        if hasattr(self, "_view") and not self.dtype.hasobject:
            return self._view.tobytes()
        return bytes.__bytes__(self)

    def __reduce__(self):
        from ._core.multiarray import scalar

        return scalar, (
            self.dtype,
            self.item() if self.dtype.hasobject else bytes(self),
        )

    def __reduce_ex__(self, protocol):
        return self.__reduce__()

    def __eq__(self, other):
        if isinstance(other, void) and self.dtype.fields is not None:
            return self.dtype == other.dtype and self.item() == other.item()
        if isinstance(other, tuple):
            return self.item() == other
        if self.dtype.hasobject:
            return False
        return super().__eq__(other)

    def __ne__(self, other):
        return not self == other

    __hash__ = bytes.__hash__


class object_(generic):
    def __new__(cls, value=None):
        return value


class longdouble(_Value, floating):
    """Real scalar in the platform long double layout."""

    def __new__(cls, value=0):
        try:
            result = super().__new__(cls, value)
        except OverflowError:
            if not isinstance(value, int):
                raise
            return super().__new__(cls, float("-inf") if value < 0 else float("inf"))
        if (
            isinstance(value, str)
            and abs(result.item()) == float("inf")
            and "inf" not in value.lower()
        ):
            import warnings

            warnings.warn(
                "overflow encountered in conversion", RuntimeWarning, stacklevel=2
            )
        return result


class clongdouble(_Value, complexfloating):
    """Two platform long double components."""


def _scalar_method(name):
    def method(self, /, *args, **kwargs):
        result = getattr(self._array_view(), name)(*args, **kwargs)
        if getattr(result, "ndim", None) == 0:
            return result[()]
        return result

    method.__name__ = name
    return method


def bind_array_methods(array_type):
    """Delegate methods on immutable scalars through a read-only 0-D view."""
    for name in (
        "all any argmax argmin argsort byteswap choose clip compress conj conjugate copy cumprod cumsum diagonal dump dumps fill flatten getfield max mean min nonzero prod put ravel repeat reshape resize round searchsorted setfield setflags sort squeeze std sum swapaxes take tobytes tofile trace transpose var view"
    ).split():
        method = _scalar_method(name)
        method.__wrapped__ = getattr(array_type, name)
        setattr(generic, name, method)


# Register the scalar tower with the standard numeric abstract base classes.
from numbers import Integral, Real, Complex, Number

Number.register(number)
Complex.register(inexact)
Integral.register(integer)
Real.register(floating)
Complex.register(complexfloating)
