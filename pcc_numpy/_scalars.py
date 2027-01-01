"""Scalar values keep their declared width when passed back into a ufunc."""


class generic:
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

    def item(self):
        return self.dtype.convert(self)

    def tolist(self):
        return self.item()

    def astype(self, dtype):
        from ._dtype import dtype as descriptor

        return descriptor(dtype).scalar(self.item(), casting=True)

    def __getitem__(self, key):
        if key == ():
            return self
        from ._array import asarray

        return asarray(self)[key]


class number(generic):
    pass


class integer(number):
    pass


class signedinteger(integer):
    pass


class unsignedinteger(integer):
    pass


class inexact(number):
    pass


class floating(inexact):
    pass


class complexfloating(inexact):
    pass


class flexible(generic):
    pass


class character(flexible):
    pass


class _Value:
    """Scalar types that are distinct from Python int, float and complex."""

    def __new__(cls, value=0):
        if isinstance(value, (tuple, list)):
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
        return str(self._value)

    def __repr__(self):
        return repr(self._value)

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
        return self._value < (other._value if isinstance(other, _Value) else other)

    def __gt__(self, other):
        return self._value > (other._value if isinstance(other, _Value) else other)

    def __le__(self, other):
        return self._value <= (other._value if isinstance(other, _Value) else other)

    def __ge__(self, other):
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
    def __index__(self):
        return self._value


class bool_(_Value, generic):
    pass


class int8(_IntValue, signedinteger):
    pass


class int16(_IntValue, signedinteger):
    pass


class int32(_IntValue, signedinteger):
    pass


class int64(_IntValue, signedinteger):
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


class complex64(_Value, complexfloating):
    pass


class float64(floating, float):
    def __new__(cls, value=0):
        if isinstance(value, (tuple, list)):
            from ._array import array

            return array(value, dtype=cls)
        return float.__new__(cls, value)


class complex128(complexfloating, complex):
    def __new__(cls, value=0):
        if isinstance(value, (tuple, list)):
            from ._array import array

            return array(value, dtype=cls)
        return complex.__new__(cls, value)


class str_(str, character):
    @property
    def dtype(self):
        from ._dtype import dtype

        return dtype("U" + str(len(self)))


class bytes_(bytes, character):
    @property
    def dtype(self):
        from ._dtype import dtype

        return dtype("S" + str(len(self)))


class void(bytes, flexible):
    pass


class object_(generic):
    def __new__(cls, value=None):
        return value


class longdouble(_Value, floating):
    """Real scalar in the platform long double layout."""


class clongdouble(_Value, complexfloating):
    """Two platform long double components."""


def _scalar_method(name):
    def method(self, *args, **kwargs):
        result = getattr(self._array_view(), name)(*args, **kwargs)
        if getattr(result, "ndim", None) == 0:
            return result[()]
        return result

    method.__name__ = name
    return method


for _name in (
    "all any argmax argmin argsort byteswap choose clip compress conj conjugate copy cumprod cumsum diagonal dump dumps fill flatten getfield max mean min nonzero prod put ravel repeat reshape resize round searchsorted setfield setflags sort squeeze std sum swapaxes take to_device tobytes tofile trace transpose var view"
).split():
    setattr(generic, _name, _scalar_method(_name))
