"""Scalar values keep their declared width when passed back into a ufunc."""


def _legacy():
    from ._core.printoptions import format_options

    return format_options.get()["legacy"]


class generic:
    def __buffer__(self, flags, /):
        if flags & 1:
            raise BufferError("scalar buffer is readonly")
        if getattr(type(self), "_object_scalar", False) or (
            isinstance(self, str) and not isinstance(self, str_)
        ):
            raise TypeError("user-defined scalar has no buffer format")
        if self.dtype.kind in "mM":
            return memoryview(self.tobytes())
        from ._buffer import export

        return export(self._array_view(), flags, scalar=True)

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
        if isinstance(key, tuple) and not key:
            return self
        from ._array import asarray

        return asarray(self)[key]


class number(generic):
    # Indexing a scalar with () is valid, but it is not a sequence.
    __iter__ = None


def _round_real(self, ndigits=None):
    if ndigits is None:
        return round(self.item())
    return self.round(ndigits)


class integer(number):
    __round__ = _round_real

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
    __round__ = _round_real

    def is_integer(self, /):
        try:
            return self.as_integer_ratio()[1] == 1
        except (OverflowError, ValueError):
            return False

    def as_integer_ratio(self, /):
        return self.item().as_integer_ratio()


class complexfloating(inexact):
    def _real_part(self):
        import warnings
        from .exceptions import ComplexWarning

        warnings.warn(
            "Casting complex values to real discards the imaginary part",
            ComplexWarning,
            stacklevel=3,
        )
        return self.item().real

    def __int__(self):
        return int(self._real_part())

    def __float__(self):
        return float(self._real_part())


class flexible(generic):
    def __init_subclass__(cls, **kwargs):
        if flexible in cls.__bases__ and cls.__module__ != __name__:
            raise TypeError("type 'numpy.flexible' is not an acceptable base type")
        super().__init_subclass__(**kwargs)


class character(flexible):
    def __int__(self):
        return int(bytes(self) if isinstance(self, bytes) else str(self))

    def __float__(self):
        return float(bytes(self) if isinstance(self, bytes) else str(self))

    def __radd__(self, other):
        return NotImplemented


def _float_divmod(a, b):
    """Common finite scalar case without constructing two zero-dimensional arrays."""
    if type(a) is not type(b) or type(a) not in (float16, float32, float64, longdouble):
        return None
    left, right = a.item(), b.item()
    inf = float("inf")
    if not right or not -inf < left < inf or not -inf < right < inf:
        return None
    q, r = divmod(left, right)
    # Let the ufunc report any overflow in the destination format.
    dt = a.dtype
    if abs(dt.convert(q)) == inf or abs(dt.convert(r)) == inf:
        return None
    return q, r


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
        if (
            cls in (float16, float32)
            and abs(obj._value) == float("inf")
            and type(value) in (float, int)
            and abs(value) != float("inf")
        ):
            from ._errors import report

            report({"over"}, "cast")
        return obj

    def __reduce__(self):
        from ._core.multiarray import scalar

        return scalar, (self.dtype, self.tobytes())

    def item(self):
        return self._value

    def __int__(self):
        return int(
            self._real_part() if isinstance(self, complexfloating) else self._value
        )

    def __float__(self):
        return float(
            self._real_part() if isinstance(self, complexfloating) else self._value
        )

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
        if type(self).__module__ not in (__name__, __package__):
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

        if isinstance(other, (tuple, list, str, bytes)) and not isinstance(
            other, generic
        ):
            return NotImplemented
        if (
            not isinstance(other, generic)
            and getattr(other, "__array_priority__", -1000000)
            > getattr(self, "__array_priority__", -1000000)
            and hasattr(other, "__rmul__")
            and not hasattr(other, "__array_ufunc__")
        ):
            return NotImplemented
        return multiply(self, other)

    def __rmul__(self, other):
        from ._ops import multiply

        if isinstance(other, (tuple, list, str, bytes)) and not isinstance(
            other, generic
        ):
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

        pair = _float_divmod(self, other)
        if pair is not None:
            return type(self)(pair[0])

        return floor_divide(self, other)

    def __rfloordiv__(self, other):
        from ._ops import floor_divide

        return floor_divide(other, self)

    def __mod__(self, other):
        from ._ops import remainder

        pair = _float_divmod(self, other)
        if pair is not None:
            return type(self)(pair[1])

        return remainder(self, other)

    def __rmod__(self, other):
        from ._ops import remainder

        return remainder(other, self)

    def __divmod__(self, other):
        from ._ops import divmod

        pair = _float_divmod(self, other)
        if pair is not None:
            return (type(self)(pair[0]), type(self)(pair[1]))
        return divmod(self, other)

    def __rdivmod__(self, other):
        from ._ops import divmod

        return divmod(other, self)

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

    def _comparison(self, other, method):
        from ._time import _Time

        if getattr(type(other), "__array_ufunc__", True) is None or isinstance(
            other, _Time
        ):
            return NotImplemented
        if isinstance(other, (tuple, list, str, bytes)):
            return method(self._array_view(), other)
        if not isinstance(other, (Number, bool_)):
            return NotImplemented
        left = self.item()
        if isinstance(other, generic):
            right = other.item()
        elif isinstance(other, (int, float, complex)):
            # Normalize Python subclasses before invoking rich comparison.
            if type(other) not in (int, float, bool, complex):
                other = next(
                    cls for cls in (int, float, complex) if isinstance(other, cls)
                )(other)
            if isinstance(self, inexact) and type(other) in (float, complex, int):
                from ._dtype import result_type

                common = result_type(self, other)
                right = common.convert(other)
                left = common.convert(left)
            else:
                right = other
        else:
            right = other
        # Complex ordering compares components lexicographically. Keep the
        # original precision here, including both long double components.
        if isinstance(left, complex) or isinstance(right, complex):
            if left != left or right != right:
                import operator

                return bool_(method is operator.ne)
            left = left.real, left.imag
            right = right.real, right.imag
        return bool_(method(left, right))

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
    @property
    def numerator(self):
        return self

    @property
    def denominator(self):
        return 1

    def __repr__(self):
        from ._core.printoptions import format_options

        if type(self).__module__ not in (__name__, __package__):
            return super().__repr__()
        if format_options.get()["legacy"] <= 125:
            return str(self)
        name = {longlong: "int64", ulonglong: "uint64"}.get(
            type(self), type(self).__name__
        )
        return f"np.{name}({self._value})"

    def __index__(self):
        return self._value


class bool_(_Value, generic):
    _instances = {}

    def __new__(cls, value=False):
        if (
            cls is not bool_
            or isinstance(value, (list, tuple))
            or (hasattr(value, "_storage") and value.ndim)
        ):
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


def _native_arithmetic(operation):
    # Defer to the reflected operator when the other scalar opts out of
    # ufuncs. Otherwise use the same promotion and exception rules as arrays.
    def calculate(self, other):
        if getattr(type(other), "__array_ufunc__", True) is None:
            return NotImplemented
        return operation(self, other)

    return calculate


for _scalar in (float64, complex128):
    for _op in ("add", "sub", "mul", "truediv", "floordiv", "mod", "divmod", "pow"):
        for _name in ("__" + _op + "__", "__r" + _op + "__"):
            setattr(_scalar, _name, _native_arithmetic(getattr(_Value, _name)))
    for _name in (
        "__abs__",
        "__neg__",
        "__pos__",
        "_comparison",
        "__lt__",
        "__le__",
        "__gt__",
        "__ge__",
        "__eq__",
        "__ne__",
    ):
        setattr(_scalar, _name, getattr(_Value, _name))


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
    def __len__(self):
        return len(self.dtype.names or ())

    def __bool__(self):
        if self.dtype.names is None:
            return any(bytes(self))
        for name in self.dtype.names:
            item = self[name]
            if self.dtype[name].subdtype:
                item = item.any()
            if item:
                return True
        return False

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
            if isinstance(value, (tuple, list)):
                from ._array import _flatten

                items = []
                _flatten(value, items, False)
                width = None
                for v in items:
                    if not isinstance(v, bytes):
                        raise TypeError(
                            f"A bytes-like object is required, not '{type(v).__name__}'"
                        )
                    length = len(bytes(v))
                    if width is not None and width != length:
                        raise TypeError(
                            "Invalid type promotion with void datatypes of different lengths"
                        )
                    width = length
                return array(value, dtype=f"V{8 if width is None else width}")
            if isinstance(value, ndarray) and value.dtype.fields is not None:
                return value if value.ndim else value[()]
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

    @property
    def base(self):
        return self._view.base if hasattr(self, "_view") else None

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
        if isinstance(key, bytes):
            raise IndexError("invalid field index")
        if isinstance(key, tuple) and not key:
            return self
        if isinstance(key, list):
            return self._array_view()[key][()]
        if hasattr(self, "_view"):
            field = self._view[key if isinstance(key, str) else self.dtype.names[key]]
            return field if field.ndim else field[()]
        name = key if isinstance(key, str) else self.dtype.names[key]
        field = self._array_view()[name]
        return field if field.ndim else field[()]

    def __deepcopy__(self, memo, /):
        from copy import deepcopy

        if self.dtype.fields is None:
            return type(self)(bytes(self))
        return type(self)(deepcopy(self.item(), memo), dtype=self.dtype)

    def __delitem__(self, key):
        raise ValueError("cannot delete scalar fields")

    def __setitem__(self, key, value):
        if not hasattr(self, "_view"):
            if self.dtype.fields is None:
                raise TypeError("scalar does not reference writable record storage")
            from ._array import ndarray

            backing = ndarray((), self.dtype)
            backing._storage[0] = self.item()
            self._view = backing
        field = key if isinstance(key, str) else self.dtype.names[key]
        if field not in self.dtype.fields:
            raise ValueError(f"no field of name {field}")
        if self.dtype.fields[field][0].kind == "O":
            self._view[field][()] = value
        else:
            self._view[field] = value

    def __buffer__(self, flags, /):
        if flags & 1:
            raise BufferError("scalar buffer is readonly")
        if self.dtype.hasobject:
            raise BufferError("object fields cannot be exposed as a raw buffer")
        from .ctypeslib import _record_buffer

        view = getattr(self, "_view", None)
        import sys

        if sys.version_info >= (3, 12) and view is not None:
            from ._buffer import export

            return export(view, flags, scalar=True, source=self)
        if view is not None and not isinstance(view._storage.raw, list):
            data = view._storage
            return _record_buffer(
                self.dtype, data.raw, data.offset + view._offset * data.pitch, (), True
            )
        return _record_buffer(self.dtype, bytes(self), 0, (), True)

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
            if self.dtype != other.dtype:
                return False
            other = other.item()
        if isinstance(other, tuple) and self.dtype.fields is not None:
            from ._comparison import array_equal

            values = self.item()
            return len(values) == len(other) and all(
                array_equal(x, y) if field.subdtype else x == y
                for (field, _), x, y in zip(
                    self.dtype._field_layout(), values, other, strict=True
                )
            )
        if self.dtype.hasobject:
            return False
        return super().__eq__(other)

    def __ne__(self, other):
        if hasattr(other, "_storage"):
            return NotImplemented
        return not self == other

    def __hash__(self):
        if self.dtype.fields is None:
            return bytes.__hash__(self)
        if not hasattr(self, "_view") or self._view.flags.writeable:
            raise TypeError("unhashable type: 'writeable void-scalar'")
        return hash(self.item())


class object_(generic):
    def __new__(cls, value=None):
        if (
            isinstance(value, (list, tuple))
            or getattr(value, "ndim", 0)
            and hasattr(value, "_storage")
        ):
            from ._array import array

            return array(value, object, copy=None)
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
