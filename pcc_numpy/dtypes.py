"""Concrete descriptor classes. Dtype spelling and casting live in _dtype."""

from ._dtype import _TYPES, dtype


class BoolDType(dtype):
    _code = "?"
    type = _TYPES[_code][3]


class Int8DType(dtype):
    _code = "b"
    type = _TYPES[_code][3]


class UInt8DType(dtype):
    _code = "B"
    type = _TYPES[_code][3]


class Int16DType(dtype):
    _code = "h"
    type = _TYPES[_code][3]


class UInt16DType(dtype):
    _code = "H"
    type = _TYPES[_code][3]


class Int32DType(dtype):
    _code = "i"
    type = _TYPES[_code][3]


class UInt32DType(dtype):
    _code = "I"
    type = _TYPES[_code][3]


class Int64DType(dtype):
    _code = "l"
    type = _TYPES[_code][3]


class UInt64DType(dtype):
    _code = "L"
    type = _TYPES[_code][3]


class LongLongDType(dtype):
    _code = "q"
    type = _TYPES[_code][3]


class ULongLongDType(dtype):
    _code = "Q"
    type = _TYPES[_code][3]


class Float16DType(dtype):
    _code = "e"
    type = _TYPES[_code][3]


class Float32DType(dtype):
    _code = "f"
    type = _TYPES[_code][3]


class Float64DType(dtype):
    _code = "d"
    type = _TYPES[_code][3]


class Complex64DType(dtype):
    _code = "F"
    type = _TYPES[_code][3]


class LongDoubleDType(dtype):
    _code = "g"
    type = _TYPES[_code][3]


class Complex128DType(dtype):
    _code = "D"
    type = _TYPES[_code][3]


class CLongDoubleDType(dtype):
    _code = "G"
    type = _TYPES[_code][3]


class ObjectDType(dtype):
    _code = "O"
    type = _TYPES[_code][3]


class BytesDType(dtype):
    _code = "S"
    type = _TYPES[_code][3]


class StrDType(dtype):
    _code = "U"
    type = _TYPES[_code][3]


class VoidDType(dtype):
    _code = "V"
    type = _TYPES[_code][3]


class DateTime64DType(dtype):
    _code = "M"
    type = _TYPES[_code][3]


class TimeDelta64DType(dtype):
    _code = "m"
    type = _TYPES[_code][3]


_NO_NA = object()


class StringDType(dtype):
    def __new__(cls, spec=None, *, na_object=_NO_NA, coerce=True, **kw):
        return object.__new__(cls)

    def __init__(self, spec=None, *, na_object=_NO_NA, coerce=True, **kw):
        super().__init__(spec, **kw)
        from ._globals import _NoValue

        if na_object is not _NO_NA and na_object is not _NoValue:
            self.na_object = na_object
        self.coerce = getattr(spec, "coerce", coerce)

    def __repr__(self):
        args = []
        if hasattr(self, "na_object"):
            args.append(f"na_object={self.na_object!r}")
        if not self.coerce:
            args.append("coerce=False")
        return f"StringDType({', '.join(args)})"

    __str__ = __repr__

    def __hash__(self):
        na = getattr(self, "na_object", _NO_NA)
        if isinstance(na, float) and na != na:
            na = float
        return hash((self.coerce, na))

    def matches_na(self, value):
        return hasattr(self, "na_object") and value is self.na_object

    def nan_like(self):
        if not hasattr(self, "na_object") or isinstance(self.na_object, str):
            return False
        try:
            return bool(self.na_object != self.na_object)
        except TypeError:
            return True

    def same_na(self, other):
        x, y = getattr(self, "na_object", _NO_NA), getattr(other, "na_object", _NO_NA)
        if x is y:
            return True
        if isinstance(x, float) and isinstance(y, float) and x != x and y != y:
            return True
        try:
            return bool(x == y)
        except (TypeError, ValueError):
            return False

    _code = "T"
    type = _TYPES[_code][3]


ByteDType = Int8DType
UByteDType = UInt8DType
ShortDType = Int16DType
UShortDType = UInt16DType
IntDType = Int32DType
UIntDType = UInt32DType
LongDType = Int64DType
ULongDType = UInt64DType

_CLASSES = {
    "?": BoolDType,
    "b": Int8DType,
    "B": UInt8DType,
    "h": Int16DType,
    "H": UInt16DType,
    "i": Int32DType,
    "I": UInt32DType,
    "l": Int64DType,
    "L": UInt64DType,
    "q": LongLongDType,
    "Q": ULongLongDType,
    "e": Float16DType,
    "f": Float32DType,
    "d": Float64DType,
    "F": Complex64DType,
    "g": LongDoubleDType,
    "D": Complex128DType,
    "G": CLongDoubleDType,
    "O": ObjectDType,
    "S": BytesDType,
    "U": StrDType,
    "V": VoidDType,
    "M": DateTime64DType,
    "m": TimeDelta64DType,
    "T": StringDType,
}

__all__ = [
    "BoolDType",
    "ByteDType",
    "BytesDType",
    "CLongDoubleDType",
    "Complex64DType",
    "Complex128DType",
    "DateTime64DType",
    "Float16DType",
    "Float32DType",
    "Float64DType",
    "Int8DType",
    "Int16DType",
    "Int32DType",
    "Int64DType",
    "IntDType",
    "LongDType",
    "LongDoubleDType",
    "LongLongDType",
    "ObjectDType",
    "ShortDType",
    "StrDType",
    "StringDType",
    "TimeDelta64DType",
    "UByteDType",
    "UInt8DType",
    "UInt16DType",
    "UInt32DType",
    "UInt64DType",
    "UIntDType",
    "ULongDType",
    "ULongLongDType",
    "UShortDType",
    "VoidDType",
]


def __dir__():
    return sorted(set(__all__) | {key for key in globals() if key.startswith("__")})
