"""Data descriptors, scalar conversion, promotion and cast safety."""

import re
import operator
import sys

from . import _scalars as s
from . import _extended
from ._storage import Buffer, rounded
from ._time import datetime64, timedelta64, normalize_unit, common_unit, can_cast_time

# char: (kind, bytes, dtype number, Python scalar)
_TYPES = {
    "?": ("b", 1, 0, s.bool_),
    "b": ("i", 1, 1, s.int8),
    "B": ("u", 1, 2, s.uint8),
    "h": ("i", 2, 3, s.int16),
    "H": ("u", 2, 4, s.uint16),
    "i": ("i", 4, 5, s.int32),
    "I": ("u", 4, 6, s.uint32),
    "l": ("i", 8, 7, s.int64),
    "L": ("u", 8, 8, s.uint64),
    "q": ("i", 8, 9, s.longlong),
    "Q": ("u", 8, 10, s.ulonglong),
    "e": ("f", 2, 23, s.float16),
    "f": ("f", 4, 11, s.float32),
    "d": ("f", 8, 12, s.float64),
    "F": ("c", 8, 14, s.complex64),
    "D": ("c", 16, 15, s.complex128),
    "g": ("f", _extended.SIZE, 13, s.longdouble),
    "G": ("c", 2 * _extended.SIZE, 16, s.clongdouble),
    "T": ("T", 16, 2056, str),
    "O": ("O", 8, 17, s.object_),
    "S": ("S", 0, 18, s.bytes_),
    "U": ("U", 0, 19, s.str_),
    "V": ("V", 0, 20, s.void),
    "M": ("M", 8, 21, datetime64),
    "m": ("m", 8, 22, timedelta64),
}
_NATIVE = "<" if sys.byteorder == "little" else ">"
_BUILTINS = {
    int: "l",
    float: "d",
    complex: "D",
    bool: "?",
    str: "U",
    bytes: "S",
    object: "O",
}
_NAMES = {
    "n": "l",
    "p": "l",
    "N": "L",
    "P": "L",
    "bool": "?",
    "bool_": "?",
    "int": "l",
    "int_": "l",
    "intp": "l",
    "uintp": "L",
    "uint": "L",
    "byte": "b",
    "ubyte": "B",
    "short": "h",
    "ushort": "H",
    "intc": "i",
    "uintc": "I",
    "long": "l",
    "ulong": "L",
    "half": "e",
    "single": "f",
    "double": "d",
    "float": "d",
    "longdouble": "g",
    "clongdouble": "G",
    "complex": "D",
    "csingle": "F",
    "cdouble": "D",
    "object": "O",
    "object_": "O",
    "bytes": "S",
    "str": "U",
    "unicode": "U",
    "void": "V",
    "a": "S",
    "?": "?",
}
for _code, (_kind, _size, _num, _type) in _TYPES.items():
    if _code == "T":
        continue
    _NAMES[_type.__name__] = _code
    if _size:
        _NAMES.setdefault(_kind + str(_size), _code)
    _BUILTINS[_type] = _code

if _extended.SIZE == 16:
    _NAMES.update(float128="g", complex256="G")
    _BUILTINS[_extended.WideFloat] = "g"
    _BUILTINS[_extended.WideComplex] = "G"


def _product(shape):
    size = 1
    for n in shape:
        if not isinstance(n, int) or n < 0:
            raise ValueError("invalid shape in dtype")
        size *= n
    return size


def _subarray_string(spec, *, warn=False):
    """Expand compact subarray formats such as 2i4 or (2,3)f8."""
    if isinstance(spec, str) and re.fullmatch(r"[<>=|]?a[0-9]*", spec):
        if warn:
            import warnings

            warnings.warn(
                "alias 'a' was deprecated in NumPy 2.0. Use 'S' instead.",
                DeprecationWarning,
                stacklevel=4,
            )
        return spec.replace("a", "S")
    if isinstance(spec, str) and spec.startswith("()"):
        return spec[2:]
    if isinstance(spec, str) and "," in spec:
        fields = re.split(r",\s*(?![^()]*\))", spec.rstrip(","))
        if len(fields) > 1 or spec.endswith(","):
            result = []
            for i, v in enumerate(fields):
                v = v.strip()
                if re.match(r"^\(\d+\)[A-Za-z0-9]", v):
                    if warn:
                        import warnings

                        warnings.warn(
                            "Passing in a parenthesized single number as a dtype shape is deprecated",
                            DeprecationWarning,
                            stacklevel=4,
                        )
                    v = v.replace(")", ",)", 1)
                result.append(("f" + str(i), v))
            return result
    if not isinstance(spec, str) or not spec or spec[0] not in "0123456789(<>|=":
        return spec
    length = re.fullmatch(r"([<>=|]?)([0-9]+)([SUV])", spec)
    if length:
        prefix, size, kind = length.groups()
        return prefix + kind + size
    match = re.fullmatch(
        r"([<>=|]?)(?:([0-9]+)|\(([0-9, ]+)\))([<>=|]?[a-zA-Z?0-9].*)", spec
    )
    if match is None:
        return spec
    prefix, count, dimensions, base = match.groups()
    if dimensions is not None and "," not in dimensions:
        raise TypeError(f"data type {spec!r} not understood")
    shape = tuple(int(n) for n in (count or dimensions).rstrip(", ").split(","))
    return (prefix + base, shape)


def _named_fields(names, entries):
    fields = dict(zip(names, entries, strict=True))
    for name, entry in zip(names, entries, strict=True):
        if len(entry) == 3 and isinstance(entry[2], str):
            if entry[2] in fields:
                raise ValueError("title already used as a field name or title")
            fields[entry[2]] = entry
    return fields


def _metadata_field(name):
    def get(self):
        return self.__dict__[name]

    def set_field(self, value):
        if name == "names" and self.__dict__.get("names") is not None:
            value = tuple(value)
            if len(value) != len(self.names):
                raise ValueError("must replace all names at once")
            if not all(isinstance(n, str) for n in value):
                raise ValueError("field name is an object and not string")
            if len(set(value)) != len(value):
                raise ValueError("duplicate field names")
            self.fields = _named_fields(value, [self.fields[k] for k in self.names])
        self.__dict__[name] = value

    return property(get, set_field)


def _scalar_code(cls):
    if issubclass(cls, dtype) and getattr(cls, "_code", None) == "T":
        return "T"
    for parent in cls.__mro__:
        if parent in _BUILTINS:
            return _BUILTINS[parent]
    return "O"


class _DTypeMeta(type):
    """Share builtin numeric descriptors across scalar types and dtype aliases."""

    __module__ = __package__
    _native = {}
    _custom = {}

    @property
    def _is_numeric(cls):
        return getattr(cls, "_code", None) == "\0" or (
            getattr(cls, "_code", None) in _TYPES and _TYPES[cls._code][0] in "biufc"
        )

    @property
    def _abstract(cls):
        return cls is dtype

    @property
    def _legacy(cls):
        return getattr(cls, "_code", None) not in ("T", "\0")

    @property
    def _parametric(cls):
        return getattr(cls, "_code", None) in ("S", "U", "V", "m", "M", "T", "\0")

    @property
    def __signature__(cls):
        import inspect

        P = inspect.Parameter
        params = []
        if cls is dtype:
            params = [
                P("dtype", P.POSITIONAL_OR_KEYWORD),
                P("align", P.POSITIONAL_OR_KEYWORD, default=False),
                P("copy", P.POSITIONAL_OR_KEYWORD, default=False),
                P("kwargs", P.VAR_KEYWORD),
            ]
        elif cls._code == "\0":
            params = [P("scaling", P.POSITIONAL_OR_KEYWORD, default=1.0)]
        elif cls._code == "T":
            params = [
                P("coerce", P.KEYWORD_ONLY, default=True),
                P("kwargs", P.VAR_KEYWORD),
            ]
        elif cls._parametric:
            param = {"U": "size", "S": "size", "V": "length", "M": "unit", "m": "unit"}[
                cls._code
            ]
            params = [P(param, P.POSITIONAL_ONLY)]
        return inspect.Signature(params)

    def __call__(cls, *args, **kwargs):
        if cls is dtype and len(args) == 1 and not kwargs:
            value = args[0]
            if isinstance(value, dtype):
                return value
            if type(value) is str:
                code = _NAMES.get(value, value)
            elif isinstance(value, type):
                code = _BUILTINS.get(value)
            else:
                code = None
            if code in _TYPES and _TYPES[code][0] in "biufcO":
                if code not in cls._native:
                    cls._native[code] = super().__call__(code)
                return cls._native[code]
        if cls is dtype:
            if "dtype" in kwargs:
                if args:
                    raise TypeError("dtype specified twice")
                args = (kwargs.pop("dtype"),)
            if not args:
                raise TypeError("dtype() missing required argument 'dtype' (pos 1)")
            value = args[0]
            if isinstance(value, bytes) and not isinstance(value, s.generic):
                if len(value) == 1 and value[0] < 24:
                    value = next(
                        (ch for ch, entry in _TYPES.items() if entry[2] == value[0]),
                        value,
                    )
                if isinstance(value, bytes):
                    try:
                        value = value.decode("ascii")
                    except UnicodeDecodeError:
                        raise TypeError("invalid byte string in dtype") from None
            cls_spec = value if isinstance(value, type) else type(value)
            if type(cls_spec).__module__ in ("_ctypes", "ctypes._endian"):
                from ._core._dtype_ctypes import dtype_from_ctypes_type

                value = dtype_from_ctypes_type(cls_spec)
            elif getattr(cls_spec, "_record_type", False) and isinstance(value, type):
                value = (value, 0)
            if isinstance(value, type) and getattr(value, "_object_scalar", False):
                if value not in cls._custom:
                    subclass = _DTypeMeta(
                        f"dtype[{value.__name__}]",
                        (dtype,),
                        dict(_code="O", type=value, __module__=__package__),
                    )
                    desc = object.__new__(subclass)
                    desc.__init__(value)
                    cls._custom[value] = desc
                    setattr(sys.modules[__package__], subclass.__name__, subclass)
                value = cls._custom[value]
            if isinstance(value, type) and value is dtype:
                raise TypeError("Cannot convert np.dtype into a dtype")
            if (
                not isinstance(value, (str, list, dict, tuple, dtype))
                and value is not None
            ):
                absent = object()
                candidate = (
                    absent
                    if isinstance(value, type)
                    else getattr(value, "__numpy_dtype__", absent)
                )
                if candidate is not absent:
                    if not isinstance(candidate, dtype):
                        raise ValueError("__numpy_dtype__ must be a dtype")
                    value = candidate
                else:
                    attr = getattr(value, "dtype", None)
                    if isinstance(attr, dtype):
                        if not (isinstance(value, type) and issubclass(value, s.void)):
                            value = attr
                    elif isinstance(attr, (bytes, str)):
                        raise ValueError("invalid dtype attribute")
                    elif (
                        attr is value
                        or isinstance(attr, type)
                        and getattr(attr, "dtype", None) is attr
                    ):
                        raise ValueError("recursive dtype attribute")
            if "metadata" in kwargs and not isinstance(kwargs["metadata"], dict):
                raise TypeError("metadata must be a dictionary")
            args = (value,) + args[1:]
        elif cls._code in ("S", "U", "V", "m", "M"):
            if not args:
                raise TypeError("parametric dtype needs an argument")
            if cls._code in ("m", "M") and isinstance(args[0], str):
                return dtype(cls._code + "8[" + args[0] + "]")
            if isinstance(args[0], int) and args[0] < 0:
                raise ValueError("negative size")
        if cls is not dtype and cls.type in cls._custom and not args and not kwargs:
            return cls._custom[cls.type]
        if (
            cls is not dtype
            and not args
            and not kwargs
            and getattr(cls, "_code", None) in _TYPES
            and _TYPES[cls._code][0] in "biufcO"
        ):
            return dtype(cls._code)
        if (
            cls is dtype
            and len(args) == 1
            and not kwargs
            and isinstance(args[0], dtype)
        ):
            return args[0]
        return super().__call__(*args, **kwargs)


class dtype(metaclass=_DTypeMeta):
    """Describe one array element, including byte order and optional fields."""

    alignment = _metadata_field("alignment")
    byteorder = _metadata_field("byteorder")
    char = _metadata_field("char")
    fields = _metadata_field("fields")
    isalignedstruct = _metadata_field("isalignedstruct")
    itemsize = _metadata_field("itemsize")
    kind = _metadata_field("kind")
    metadata = _metadata_field("metadata")
    name = _metadata_field("name")
    names = _metadata_field("names")
    num = _metadata_field("num")
    shape = _metadata_field("shape")
    subdtype = _metadata_field("subdtype")

    type = None

    @property
    def flags(self):
        if self.fields is not None:
            flags = 16
            for field, _ in self._field_layout():
                flags |= field.flags & 27
            return flags | (63 if self.hasobject else 0)
        if self.subdtype:
            return self.base.flags & 27
        if self.kind == "U":
            return 8
        return 63 if self.kind == "O" else 0

    @property
    def isbuiltin(self):
        if getattr(self.type, "_object_scalar", False):
            return 2
        return int(
            self.isnative
            and not self.fields
            and not self.metadata
            and self.kind not in "Mm"
            and (self.kind not in "SUV" or self.itemsize == 0)
        )

    def __class_getitem__(cls, key):
        from types import GenericAlias

        if isinstance(key, tuple) and len(key) != 1:
            raise TypeError("dtype expects a single type argument")
        return GenericAlias(cls, key)

    def __new__(cls, spec=None, align=False, copy=False, metadata=None):
        if cls is dtype:
            if type(spec) is int:
                raise TypeError("an integer is not a dtype")
            if isinstance(spec, s.generic):
                spec = spec.dtype
            from .dtypes import _CLASSES

            spec = _subarray_string(spec)

            if isinstance(spec, dtype):
                code = spec.char
            elif spec is None:
                code = "d"
            elif isinstance(spec, type):
                code = _scalar_code(spec)
            elif isinstance(spec, str):
                key = spec.lstrip("|=<>").partition("[")[0]
                if len(key) > 1 and key[0] in "aSUV" and key[1:].isdigit():
                    key = key[0]
                code = "S" if key == "c" else _NAMES.get(key, key)
            elif isinstance(spec, tuple) and len(spec) == 2:
                base = (
                    dtype("V")
                    if getattr(spec[0], "_record_type", False)
                    else dtype(spec[0])
                )
                code = (
                    base.char
                    if (
                        isinstance(spec[1], tuple)
                        and not spec[1]
                        or (
                            isinstance(spec[1], int)
                            and base.kind in "SUV"
                            and not base.itemsize
                        )
                    )
                    else "V"
                )
            else:
                code = "V"
            cls = (
                type(spec)
                if isinstance(spec, dtype) and code == "\0"
                else _CLASSES.get(code, dtype)
            )
        return object.__new__(cls)

    def __init__(self, spec=None, align=False, copy=False, metadata=None):
        if type(align) is int:
            import warnings
            from .exceptions import VisibleDeprecationWarning

            warnings.warn(
                f"dtype(): align should be passed as Python or NumPy boolean but got {type(align).__name__}",
                VisibleDeprecationWarning,
                stacklevel=2,
            )
        spec = _subarray_string(spec, warn=True)
        if isinstance(spec, s.generic):
            spec = spec.dtype
        self.fields = None
        self.names = None
        self.subdtype = None
        self.shape = ()
        self.unit = "generic"
        self.metadata = metadata
        self.isalignedstruct = False
        if isinstance(spec, dtype):
            self.__dict__.update(spec.__dict__)
            if metadata is not None:
                self.metadata = metadata
            return
        if isinstance(spec, (list, dict)):
            self._record(spec, align)
            self.metadata = metadata
            return
        if isinstance(spec, tuple):
            if len(spec) != 2:
                raise TypeError("Tuple must have size 2")
            base, shape = spec
            if isinstance(base, type) and getattr(base, "_record_type", False):
                rec = (
                    dtype("V" + str(shape)) if isinstance(shape, int) else dtype(shape)
                )
                if rec.kind != "V":
                    raise TypeError("record requires a void dtype")
                self.__init__(rec)
                self.type = base
                self.name = "record" + (str(self.itemsize * 8) if self.itemsize else "")
                return
            base = dtype(base)
            if isinstance(shape, (str, dtype, dict)) or (
                isinstance(shape, list) and shape and isinstance(shape[0], tuple)
            ):
                union = dtype(shape)
                if base.kind == "V" and not base.itemsize and base.fields is None:
                    self.__init__(union)
                    return
                if base.itemsize != union.itemsize:
                    raise ValueError("mismatch in size of old and new data-descriptor")
                if base.hasobject or union.hasobject:
                    if (
                        base.kind == "O"
                        and union.names
                        and len(union.names) == 1
                        and union[0].kind == "O"
                        and union.fields[union.names[0]][1] == 0
                    ):
                        self.__init__(base)
                        self.names = union.names
                        self.fields = union.fields
                        return
                    raise ValueError("cannot reinterpret references as another dtype")
                self.__init__(base)
                self.fields = union.fields
                self.names = union.names
                return
            if (
                isinstance(shape, int)
                and base.kind in "SUV"
                and not base.itemsize
                and base.fields is None
            ):
                if shape < 0 or shape * (4 if base.kind == "U" else 1) > 2147483647:
                    raise ValueError("invalid itemsize in generic type tuple")
                self.__init__(base.kind + str(shape))
                return
            if hasattr(shape, "__index__") and not getattr(shape, "ndim", 0):
                shape = (operator.index(shape),)
            else:
                shape = tuple(operator.index(n) for n in shape)
            if (
                len(shape) > 64
                or any(n > 2147483647 for n in shape)
                or _product(shape) * base.itemsize > 2147483647
            ):
                raise ValueError("invalid shape in fixed-type tuple")
            if not shape:
                self.__init__(base)
                return
            self.__init__("V" + str(_product(shape) * base.itemsize))
            self.metadata = metadata
            self.subdtype = (base, shape)
            self.shape = shape
            self.alignment = base.alignment
            return
        if spec is None:
            spec = self._code
        if isinstance(spec, int) and getattr(self, "_code", None) in ("S", "U", "V"):
            spec = self._code + str(spec)
        if isinstance(spec, type):
            if issubclass(spec, s.generic) and getattr(spec, "_object_scalar", False):
                self.__init__("O", metadata=metadata)
                self.type = spec
                self.name = spec.__name__
                return
            if issubclass(spec, s.void) and spec is not s.void:
                inherited = getattr(spec, "dtype", None)
                self.__init__(inherited if isinstance(inherited, dtype) else "V")
                self.type = spec
                self.name = spec.__name__
                return
            spec = _scalar_code(spec)
        if not isinstance(spec, str) or not spec:
            raise TypeError(f"Cannot interpret {spec!r} as a data type")
        order = "="
        if spec[0] in "|=<>":
            order, spec = spec[0], spec[1:]
        if "[" in spec and spec.endswith("]"):
            spec, self.unit = spec[:-1].split("[", 1)
            self.unit = normalize_unit(self.unit)
        length = None
        if len(spec) > 1 and spec[0] in "aSUV" and spec[1:].isdigit():
            length = int(spec[1:])
            spec = spec[0]
        if spec == "c":
            length = 1
        self.char = "S" if spec == "c" else _NAMES.get(spec, spec)
        if self.char not in _TYPES:
            if spec in ("int0", "uint0", "bool8", "str0", "bytes0", "void0", "object0"):
                raise TypeError(f"{spec} was removed in NumPy 2.0")
            raise TypeError(f"unknown dtype {spec!r}")
        self.kind, self.itemsize, self.num, self.type = _TYPES[self.char]
        if spec == "c":
            self.char = "c"
        kind = self.kind
        if self.unit != "generic" and kind not in "Mm":
            raise TypeError("only time dtypes have units")
        if length is not None:
            self.itemsize = length * (4 if kind == "U" else 1)
            if self.itemsize > 2147483647:
                raise TypeError("data type size is too large")
        self.byteorder = (
            "|"
            if self.itemsize == 1 or kind in "SVOT"
            else ("=" if order in ("|", _NATIVE) else order)
        )
        self.alignment = {"S": 1, "V": 1, "U": 4, "T": 8, "c": self.itemsize // 2}.get(
            kind, self.itemsize
        )
        self.name = {
            "b": "bool",
            "O": "object",
            "T": "StringDType128",
            "M": "datetime64",
            "m": "timedelta64",
            "S": "bytes",
            "U": "str",
            "V": "void",
        }.get(kind, self.type.__name__)
        if self.char in "gG":
            self.name = ("float" if self.char == "g" else "complex") + str(
                self.itemsize * 8
            )
        if kind in "iu":
            self.name = ("uint" if kind == "u" else "int") + str(self.itemsize * 8)
        if kind in "SUV" and self.itemsize:
            self.name += str(8 * self.itemsize)
        if self.unit != "generic":
            self.name += "[" + self.unit + "]"

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
            return
        if (
            self.kind not in "mM"
            or not isinstance(state, tuple)
            or len(state) != 9
            or state[0] != 4
        ):
            raise ValueError("invalid dtype state")
        payload = state[-1]
        if not isinstance(payload, tuple) or len(payload) != 2:
            raise ValueError("invalid time metadata")
        meta, info = payload
        if not isinstance(info, tuple) or len(info) != 4:
            raise TypeError("invalid time unit state")
        order = state[1]
        if isinstance(order, bytes):
            order = order.decode("ascii")
        if order not in ("=", "<", ">"):
            raise ValueError("invalid byte order")
        unit = normalize_unit(info[:2])
        restored = dtype(
            f"{order}{self.kind}8[{unit}]",
            **({"metadata": meta} if meta is not None else {}),
        )
        self.__dict__.update(restored.__dict__)

    def _record(self, spec, align):
        offset, alignment = 0, 1
        starts, titles, size = None, None, None
        if isinstance(spec, dict):
            if ("names" in spec) != ("formats" in spec):
                raise ValueError("names and formats are both required")
            if "names" in spec:
                if any(isinstance(spec[k], set) for k in ("names", "formats")):
                    raise TypeError("field names and formats must be sequences")
                entries = list(zip(spec["names"], spec["formats"], strict=True))
                starts, titles = spec.get("offsets"), spec.get("titles")
                size = spec.get("itemsize")
                align = align or spec.get("aligned", False)
                if any(
                    v is not None and len(v) != len(entries) for v in (starts, titles)
                ):
                    raise ValueError("field arrays must have equal lengths")
            else:
                if any(
                    not isinstance(entry, tuple)
                    or len(entry) not in (2, 3)
                    or not hasattr(entry[1], "__index__")
                    for entry in spec.values()
                ):
                    raise ValueError(
                        "each field needs a dtype, integer offset and optional title"
                    )
                rows = [
                    (name, entry)
                    for name, entry in spec.items()
                    if not (len(entry) == 3 and entry[2] == name)
                ]
                rows.sort(key=lambda item: item[1][1])
                entries = [(name, v[0]) for name, v in rows]
                starts = [v[1] for _, v in rows]
                titles = [v[2] if len(v) == 3 else None for _, v in rows]
        else:
            entries = spec
        fields = {}
        for i, entry in enumerate(entries):
            name, fmt = entry[:2]
            title = titles[i] if titles is not None else None
            if isinstance(name, tuple):
                title, name = name
            name = name or f"f{i}"
            if not isinstance(name, str):
                raise TypeError("field names must be strings")
            if name in fields:
                raise ValueError("duplicate field name")
            if isinstance(fmt, (list, dict)) and align:
                fmt = dtype(fmt, align=True)
            dt = dtype((fmt, entry[2]) if len(entry) == 3 else fmt)
            if align:
                alignment = max(alignment, dt.alignment)
                offset += -offset % dt.alignment
            start = operator.index(starts[i]) if starts is not None else offset
            if start > sys.maxsize:
                raise OverflowError("offset is too large")
            if start < 0 or (align and start % dt.alignment):
                raise ValueError("invalid field offset")
            stop = start + dt.itemsize
            if start < offset:
                for other, begin, *_ in fields.values():
                    if (other.hasobject or dt.hasobject) and max(begin, start) < min(
                        stop, begin + other.itemsize
                    ):
                        raise TypeError("overlapping object fields are not allowed")
            fields[name] = (dt, start) if title is None else (dt, start, title)
            offset = max(offset, stop)
        offset += -offset % alignment
        size = offset if size is None else operator.index(size)
        if size < offset or size % alignment:
            raise ValueError("invalid record size")
        self.__init__("V" + str(size))
        self.alignment = alignment
        self.names = tuple(fields)
        self.fields = _named_fields(self.names, list(fields.values()))
        self.isalignedstruct = align

    def _field_name(self, key):
        info = self.fields[key]
        return (info[2], key) if len(info) == 3 else key

    def _field_layout(self):
        """Physical fields in logical order, without duplicate title aliases."""
        return (self.fields[name][:2] for name in self.names)

    @property
    def base(self):
        return self.subdtype[0] if self.subdtype else self

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def hasobject(self):
        return (
            getattr(self, "_object_view", False)
            or self.kind in "OT"
            or (self.subdtype is not None and self.base.hasobject)
            or (
                self.fields is not None
                and any(t.hasobject for t, _ in self._field_layout())
            )
        )

    @property
    def isnative(self):
        if self.fields is not None:
            return all(t.isnative for t, _ in self._field_layout())
        return self.byteorder in ("=", "|", _NATIVE)

    @property
    def order(self):
        return (
            sys.byteorder
            if self.isnative
            else ("big" if self.byteorder == ">" else "little")
        )

    @property
    def component(self):
        if self.kind != "c":
            return self
        if self.char == "G":
            return dtype(self.byteorder + "g")
        return dtype(self.byteorder + "f" + str(self.itemsize // 2))

    @property
    def str(self):
        if self.kind == "T":
            return "StringDType()"
        order = _NATIVE if self.byteorder == "=" else self.byteorder
        count = self.itemsize // 4 if self.kind == "U" else self.itemsize
        unit = "[" + self.unit + "]" if self.unit != "generic" else ""
        return order + self.kind + ("" if self.kind == "O" else str(count)) + unit

    @property
    def descr(self):
        if self.fields is None:
            return [("", self.str)]
        fields = []
        end = 0
        for key in self.names:
            field, offset, *title = self.fields[key]
            if title:
                key = (title[0], key)
            if offset < end:
                raise ValueError(
                    "dtype.descr is not defined for overlapping or out-of-order fields"
                )
            if offset > end:
                fields.append(("", f"|V{offset - end}"))

            def describe(dt):
                if dt.subdtype:
                    return describe(dt.base), dt.shape
                return dt.descr if dt.fields is not None else dt.str

            fmt = describe(field.base)
            fields.append((key, fmt, field.shape) if field.shape else (key, fmt))
            end = offset + field.itemsize
        if self.itemsize > end:
            fields.append(("", f"|V{self.itemsize - end}"))
        return fields

    def __len__(self):
        return len(self.names or ())

    def __bool__(self):
        return True

    def __getitem__(self, key):
        if self.fields is None:
            raise KeyError(key)
        if isinstance(key, list):
            if not all(isinstance(n, str) for n in key):
                raise TypeError("field names must be strings")
            if len(set(key)) != len(key):
                raise ValueError("duplicate field names")
            for n in key:
                if n not in self.names:
                    raise KeyError(n)
            selected = dtype(
                dict(
                    names=key,
                    formats=[self[k] for k in key],
                    offsets=[self.fields[k][1] for k in key],
                    titles=[
                        self.fields[k][2] if len(self.fields[k]) > 2 else None
                        for k in key
                    ],
                    itemsize=self.itemsize,
                ),
                align=self.isalignedstruct,
            )
            selected._object_view = self.hasobject
            return selected
        if not isinstance(key, str):
            key = self.names[operator.index(key)]
        return self.fields[key][0]

    def __repr__(self):
        from ._core._dtype import __repr__ as dtype_repr

        if getattr(self.type, "_record_type", False):
            if self.fields is None:
                return f"dtype('V{self.itemsize or ''}')"
            return f"dtype({self!s})"
        return dtype_repr(self)

    def __str__(self):
        from ._core._dtype import __str__ as dtype_str

        if getattr(self.type, "_record_type", False):
            if self.fields is None:
                return self.str
            # The record constructor in the public repr is numpy.record.
            plain = dtype(self, copy=True)
            plain.type = s.void
            return f"(numpy.record, {dtype_str(plain)})"
        if self.fields is not None and self.kind in "biufc":
            plain = dtype(self, copy=True)
            plain.type = s.void
            return f"(numpy.{self.type.__name__}, {dtype_str(plain)})"
        return dtype_str(self)

    def __eq__(self, other):
        if not isinstance(other, dtype):
            if not isinstance(other, (str, type, list, dict, tuple)):
                return False
            try:
                other = dtype(other)
            except (TypeError, ValueError):
                return False
        if self.kind == other.kind == "O":
            return self.type is other.type
        if self.kind == other.kind == "T":
            return self.coerce == other.coerce and self.same_na(other)
        return (
            self.str == other.str
            and self.fields == other.fields
            and self.names == other.names
            and self.subdtype == other.subdtype
        )

    def __hash__(self):
        fields = (
            None
            if self.fields is None
            else tuple((name, self.fields[name]) for name in self.names)
        )
        return hash(
            (self.str, self.subdtype, fields, self.type if self.kind == "O" else None)
        )

    def newbyteorder(self, new_order="S", /):
        code = new_order[0].upper()
        if self.fields is not None:
            return dtype(
                dict(
                    names=self.names,
                    formats=[
                        t.newbyteorder(new_order) for t, _ in self._field_layout()
                    ],
                    offsets=[i for _, i in self._field_layout()],
                    titles=[
                        self.fields[k][2] if len(self.fields[k]) > 2 else None
                        for k in self.names
                    ],
                    itemsize=self.itemsize,
                ),
                align=self.isalignedstruct,
                **({"metadata": self.metadata} if self.metadata is not None else {}),
            )
        if self.subdtype:
            return dtype(
                (self.base.newbyteorder(new_order), self.shape),
                **({"metadata": self.metadata} if self.metadata is not None else {}),
            )
        if code in ("I", "|") or self.byteorder == "|":
            return self
        if code == "S":
            code = ">" if self.order == "little" else "<"
        code = {"L": "<", "B": ">", "N": "="}.get(code, code)
        if code not in ("<", ">", "="):
            raise ValueError("unknown byte order")
        result = dtype(self, copy=True)
        result.byteorder = code
        return result

    def allocate(self, size):
        if self.kind == "T":
            from ._storage import StringBuffer

            return StringBuffer(self, size)
        return Buffer(self, size)

    def convert(self, value, casting=False):
        k = self.kind
        if isinstance(value, s._Value) and k != "O":
            value = value.item()
            casting = True
        if self.fields is not None:
            if hasattr(value, "_storage") and value.ndim == 0:
                value = value.item()
                casting = True
            if isinstance(value, s.generic) and value.dtype.fields is not None:
                value = value.item()
            if not isinstance(value, tuple):
                value = (value,) * len(self.names)
            return tuple(
                cast_for_write(t, x, set(), casting=casting)
                for (t, _), x in zip(self._field_layout(), value, strict=True)
            )
        if self.subdtype:
            if hasattr(value, "_storage"):
                value = value.tolist()
                casting = True
            if isinstance(value, (str, bytes)) or not hasattr(value, "__len__"):
                value = (value,) * _product(self.shape)
            if (
                len(self.shape) > 1
                and len(value) == self.shape[0]
                and len(value)
                and isinstance(value[0], (list, tuple))
            ):

                def unpack_field(values, shape):
                    if not shape:
                        yield values
                        return
                    if len(values) != shape[0]:
                        raise ValueError("incorrect field shape")
                    for part in values:
                        yield from unpack_field(part, shape[1:])

                value = tuple(unpack_field(value, self.shape))
            if len(value) != _product(self.shape):
                raise ValueError("incorrect field shape")
            return tuple(self.base.convert(v, casting) for v in value)
        if k == "O":
            if self.type is not s.object_ and not isinstance(value, self.type):
                if isinstance(value, s.generic) and getattr(
                    self.type, "_object_scalar", False
                ):
                    value = value.item()
                return self.type(value)
            return value
        if k == "T":
            if hasattr(self, "na_object") and value is self.na_object:
                return value
            if not getattr(self, "coerce", True) and not isinstance(value, str):
                raise ValueError("StringDType string coercion is disabled")
            if isinstance(value, bytes):
                return value.decode("utf8")
            return str(value)
        if k == "b":
            return bool(value)
        if k in "mM":
            if isinstance(value, s.generic) and value.dtype.kind in "biufc":
                value = value.item()
                casting = True
            if casting and isinstance(value, complex):
                value = value.real
            if casting and isinstance(value, float) and not -_INF < value < _INF:
                from ._time import NAT

                return NAT
            if casting and isinstance(value, float):
                value = int(value)
            if casting and isinstance(value, int):
                return (int(value) + (1 << 63)) % (1 << 64) - (1 << 63)
            if k == "M" and isinstance(value, (str, bytes)) and self.unit != "generic":
                from ._time import time_parts, rescale

                ticks, src = time_parts(value, True)
                ticks = rescale(ticks, src, self.unit, True)
                return (ticks + (1 << 63)) % (1 << 64) - (1 << 63)
            return int(self.type(value, self.unit))
        if k in "SU" and isinstance(value, timedelta64):
            value = int(value)
        if k in "SU" and isinstance(value, s.void) and value.dtype.fields is not None:
            if not can_cast(value.dtype, self, casting="unsafe"):
                raise TypeError(
                    f"Cannot cast array data from {value.dtype!r} to {self!r}."
                )
            value = str(value.item())
        if k == "U":
            return (value.decode("ascii") if isinstance(value, bytes) else str(value))[
                : self.itemsize // 4
            ]
        if k in "SV":
            return (
                bytes(value)
                if isinstance(value, (bytes, bytearray))
                else str(value).encode("ascii")
            )[: self.itemsize]
        if value is None and k in "fc":
            value = complex(float("nan"), float("nan")) if k == "c" else float("nan")
        if k == "c":
            if isinstance(value, bytes):
                value = value.decode("ascii")
            if self.itemsize == 32:
                z = (
                    value
                    if isinstance(value, (int, float, complex))
                    else complex(value)
                )
                return _extended.WideComplex(rounded(z.real, 16), rounded(z.imag, 16))
            z = complex(value)
            return complex(
                rounded(z.real, self.itemsize // 2), rounded(z.imag, self.itemsize // 2)
            )
        if isinstance(value, complex) and casting:
            value = value.real
        if k == "f":
            return rounded(value, self.itemsize)
        v = int(value)
        limit = 1 << (8 * self.itemsize)
        lo = -limit // 2 if k == "i" else 0
        if not lo <= v < lo + limit:
            if (
                not casting
                and isinstance(value, (int, str, bytes))
                and not isinstance(value, s.generic)
            ):
                raise OverflowError(f"Python integer {v} out of bounds for {self.name}")
            v = (v - lo) % limit + lo
        return v

    def scalar(self, value, casting=False):
        value = self.convert(value, casting)
        if self.kind in "mM":
            return self.type(value, self.unit)
        if self.kind == "V":
            return s.void(value, self)
        if self.kind in "OVT":
            return value
        return self.type(value)


def check_same_value(value, target):
    """Check an exact conversion, including each complex component."""

    def same(a, b):
        return a == b or (a != a and b != b)

    try:
        converted = target.convert(value, casting=True)
        if same(value.real, converted.real) and same(value.imag, converted.imag):
            return
    except (OverflowError, ValueError):
        pass
    raise ValueError(f"value {value!r} cannot be represented exactly as {target}")


def cast_for_write(dt, value, flags, *, casting=False):
    """Cast one assigned element and accumulate IEEE exceptions for the write."""
    if dt.kind == "V" and dt.fields is None and not dt.subdtype:
        if isinstance(value, s.generic) and value.dtype.kind in "biufcmM":
            return value.tobytes()[: dt.itemsize].ljust(dt.itemsize, b"\0")
        if type(value) in (int, float, bool, complex) and not casting:
            raise TypeError("a bytes-like object is required")
    if dt.kind in "SUV" and hasattr(value, "_storage") and not value.ndim:
        value = value.item()
        casting = True
    if dt.kind not in "iufc":
        return dt.convert(value, casting)
    if dt.kind == "i" and type(value) is float and not -(1 << 63) <= value < 1 << 63:
        if not casting:
            if value != value:
                raise ValueError("cannot convert float NaN to integer")
            raise OverflowError("integer out of range")
        if -_INF < value < _INF:
            flags.add("invalid")
            return dt.convert(-(1 << 63), True)
    if dt.kind == "c" and isinstance(value, bytes):
        value = value.decode("ascii")
    scalar = isinstance(value, s.generic)
    if scalar:
        if isinstance(value, (datetime64, timedelta64)) and (
            casting or dt.kind in "fc"
        ):
            value = int(value)
        elif not casting and dt.kind == "i":
            number = value.item()
            if isinstance(number, (int, float)) and not -(1 << 63) <= number < 1 << 63:
                if number != number:
                    raise ValueError("cannot convert float NaN to integer")
                raise OverflowError("integer out of range")
            value = number
        else:
            value = value.item()
        casting = True
    if dt.kind in "iu" and (casting or scalar):
        real = value.real if isinstance(value, complex) else value
        if isinstance(real, float) and not -_INF < real < _INF:
            flags.add("invalid")
            # Narrow integer casts pass through a machine integer first.
            width = max(dt.itemsize * 8, 32)
            if real != real:
                v = 0
            elif real < 0:
                v = 0 if dt.kind == "u" else -(1 << (width - 1))
            else:
                v = (1 << (width - (dt.kind == "i"))) - 1
            return dt.convert(v, True)
    result = dt.convert(value, casting)
    if dt.kind == "f" and abs(result) == _INF:
        original = value.real if isinstance(value, complex) else value
        if isinstance(original, (bytes, str)):
            original = float(original)
        if -_INF < original < _INF:
            flags.add("over")
    if dt.kind == "c" and (abs(result.real) == _INF or abs(result.imag) == _INF):
        original = complex(value) if isinstance(value, (str, bytes)) else value
        if (
            abs(result.real) == _INF
            and -_INF < original.real < _INF
            or abs(result.imag) == _INF
            and -_INF < original.imag < _INF
        ):
            flags.add("over")
    return result


_INF = float("inf")


def infer_scalar(value):
    if isinstance(value, s.generic):
        return value.dtype
    if isinstance(value, int) and not -(1 << 63) <= value < 1 << 63:
        return dtype("uint64" if 0 <= value < 1 << 64 else object)
    if isinstance(value, (str, bytes)):
        return dtype(("U" if isinstance(value, str) else "S") + str(max(1, len(value))))
    return dtype(type(value))


def _as_dtype(a):
    if not isinstance(a, type) and hasattr(a, "dtype"):
        return a.dtype
    if isinstance(a, (float, complex, int)):
        return dtype(type(a))
    return dtype(a)


def _chars(dt):
    if dt.kind in "US":
        return dt.itemsize // (4 if dt.kind == "U" else 1)
    if dt.kind in "iu":
        bits = 8 * dt.itemsize
        return len(str((1 << bits) - 1)) + (dt.kind == "i")
    if dt.char in ("g", "G"):
        return 48 if dt.char == "g" else 96
    if dt.kind == "V" and not dt.fields:
        return dt.itemsize
    return {"b": 5, "f": 32, "c": 64}.get(dt.kind, 0)


def promote_types(left, right):
    a, b = dtype(left), dtype(right)
    if a is b and a.isnative and a.fields is None and not a.subdtype:
        return a
    result = _common_dtype(a, b)
    if a is b and a.isnative and a.fields is not None and a == result:
        return a
    if (
        a is b
        and a.isnative
        and a.metadata is not None
        and (a.fields is not None or a.subdtype)
    ):
        return dtype(result, metadata=a.metadata)
    if result.kind in "SU" or (
        result.kind == "V" and result.names is None and result.subdtype is None
    ):
        # A sufficiently wide original string can be reused, including its
        # metadata. Equal widths prefer the left input after its conversion.
        if result.kind == a.kind and result.itemsize == a.itemsize:
            return a if a.isnative else a.newbyteorder("=")
        if (
            result.kind == b.kind
            and result.itemsize == b.itemsize
            and (a.kind == b.kind or _chars(a) < _chars(b))
        ):
            return b if b.isnative else b.newbyteorder("=")
        return result
    if not result.isnative:
        result = result.newbyteorder("=")
    if result.metadata is not None:
        result = dtype(result, copy=True)
        result.metadata = None
    return result


def _common_dtype(a, b):
    if a == b and a.fields is None and a.subdtype is None:
        return a.newbyteorder("=") if not a.isnative else a
    for custom, other in ((a, b), (b, a)):
        if custom.kind == "\0":
            return custom._promote(other)
        if getattr(custom.type, "_object_scalar", False):
            if other.kind == "O":
                return dtype(object)
            if other.char in custom.type._safe_from:
                return custom
            if other.char in custom.type._safe_to:
                return other
            raise TypeError(
                "Cannot promote these types because no common DType exists for the given inputs"
            )
    if a.fields is not None and b.fields is not None:
        if a.names != b.names or any(
            a._field_name(k) != b._field_name(k) for k in a.names
        ):
            raise TypeError("field names and titles must agree")
        return dtype(
            [
                (a._field_name(name), promote_types(a[name], b[name]))
                for name in a.names
            ],
            align=a.isalignedstruct or b.isalignedstruct,
        )
    if a.subdtype and b.subdtype and a.shape == b.shape:
        return dtype((promote_types(a.base, b.base), a.shape))
    if "O" in (a.kind, b.kind):
        return dtype(object)
    if "T" in (a.kind, b.kind):
        if a.kind in "TU" and b.kind in "TU":
            if a.kind != "T":
                return b
            if b.kind != "T":
                return a
            if hasattr(a, "na_object") and hasattr(b, "na_object") and not a.same_na(b):
                raise TypeError(
                    "Cannot combine incompatible StringDType missing values"
                )
            return b if hasattr(b, "na_object") else a
        raise TypeError("cannot promote a variable string with this dtype")
    if "V" in (a.kind, b.kind):
        raise TypeError("incompatible structured dtypes")
    if a.kind in "mM" or b.kind in "mM":
        if a.kind not in "mM" or b.kind not in "mM":
            time = b if b.kind in "mM" else a
            other = a if time is b else b
            if time.kind == "m" and other.kind in "biu" and other.char not in "LQ":
                return time
            raise TypeError("incompatible date and numeric types")
        unit = common_unit(a.unit, b.unit, "M" in (a.kind, b.kind))
        return dtype(("M" if "M" in (a.kind, b.kind) else "m") + "8[" + unit + "]")
    if a.kind in "US" or b.kind in "US":
        return dtype(
            ("U" if "U" in (a.kind, b.kind) else "S") + str(max(_chars(a), _chars(b)))
        )
    if "buifc".index(a.kind) > "buifc".index(b.kind):
        a, b = b, a
    if a.kind == "b":
        return b.newbyteorder("=")
    if a.kind == b.kind:
        return dtype(a.kind + str(max(a.itemsize, b.itemsize)))
    if b.kind == "i":
        width = max(2 * a.itemsize, b.itemsize)
        return dtype("i" + str(width) if width <= 8 else "d")
    need = a.itemsize if a.kind == "f" else min(8, a.itemsize * 2)
    return dtype(b.kind + str(max(b.itemsize, need * (2 if b.kind == "c" else 1))))


promote = promote_types


def result_type(*args):
    if not args:
        raise ValueError("at least one array or dtype is required")
    # Resolve inexact types first. Combining int16 and uint16 first
    # would spuriously widen the result when float16 is also present.
    explicit = [
        _as_dtype(x) for x in args if type(x) not in (bool, int, float, complex)
    ]
    if explicit and all(t.kind in "biufc" for t in explicit):
        explicit.sort(key=lambda t: t.kind not in "fc")
    strong = None
    for t in explicit:
        strong = t if strong is None else promote_types(strong, t)
    weak = [dtype(type(x)) for x in args if type(x) in (bool, int, float, complex)]
    for t in weak:
        if strong is None:
            strong = t
        elif strong.kind == "b" or strong.kind == "O" or t.kind == "O":
            strong = promote_types(strong, t)
        elif t.kind == "c" and strong.kind != "c":
            # Python complex is weak. Preserve an extended real operand's
            # component precision when choosing the complex loop.
            strong = dtype({"e": "F", "f": "F", "g": "G"}.get(strong.char, "D"))
        elif t.kind == "f" and strong.kind in "iu":
            strong = t
    if strong.fields is not None:
        return dtype(
            [
                (strong._field_name(key), result_type(strong[key]))
                for key in strong.names
            ],
            align=strong.isalignedstruct,
        )
    if strong.subdtype:
        return dtype((result_type(strong.base), strong.shape))
    if strong.kind in "biufc" and strong.metadata is None:
        return dtype(strong.char)
    return strong if strong.isnative else strong.newbyteorder("=")


def can_cast(from_, to, casting="safe"):
    source, target = from_, to
    if source is None or target is None:
        raise TypeError("a dtype is required")
    if type(source) in (int, float, bool, complex):
        raise TypeError("can_cast requires an array, scalar type or dtype")
    a, b = _as_dtype(source), dtype(target)
    if casting not in ("no", "equiv", "safe", "same_kind", "unsafe"):
        raise ValueError("invalid casting mode")
    if a == b:
        return True
    if a.kind == "\0" or b.kind == "\0":
        custom = a if a.kind == "\0" else b
        return custom._can_cast(a, b, casting)
    if a.subdtype and b.subdtype:
        return (casting == "unsafe" or a.shape == b.shape) and can_cast(
            a.base, b.base, casting
        )
    if a.fields is not None and b.fields is not None:
        if len(a.names) != len(b.names) or (
            casting in ("no", "equiv") and a.names != b.names
        ):
            return False
        return all(
            can_cast(a[na], b[nb], casting)
            for na, nb in zip(a.names, b.names, strict=True)
        )
    if casting == "unsafe":
        if a.fields is not None and b.kind not in "OV":
            return len(a.names) == 1 and can_cast(a[a.names[0]], b, casting)
        if a.subdtype and b.kind not in "OV":
            return can_cast(a.base, b, casting)
        return True
    if getattr(b.type, "_object_scalar", False):
        return casting in ("safe", "same_kind") and a.char in b.type._safe_from
    if getattr(a.type, "_object_scalar", False):
        return casting in ("safe", "same_kind") and (
            b.kind == "O" or b.char in a.type._safe_to
        )
    if b.kind == "V" and not b.subdtype and b.fields is None:
        if a.kind == "V" and not b.itemsize and not a.fields and not a.subdtype:
            return True
        return (
            casting in ("safe", "same_kind")
            and (not b.itemsize or a.itemsize <= b.itemsize)
            and not a.hasobject
        )
    if b.kind in "SU" and not b.itemsize and casting in ("safe", "same_kind"):
        return a.kind in "biufcS" or a.kind == b.kind
    if casting == "no":
        return False
    if b.kind == "T" and casting in ("same_kind", "safe"):
        if a.kind == "T":
            return (
                not hasattr(a, "na_object")
                or hasattr(b, "na_object")
                or casting == "same_kind"
            )
        return a.kind in "biuUT"
    if a.kind == "T" and b.kind != "O":
        return False
    if a.newbyteorder("=") == b.newbyteorder("="):
        return True
    if casting == "equiv":
        return False
    if b.kind in "mM":
        return can_cast_time(a, b, casting)
    if b.kind == "O" or (b.kind == "T" and a.kind == "U"):
        return True
    if a.kind == "O":
        return False
    if casting == "same_kind":
        order = "buifcSU"
        if a.kind in order and b.kind in order:
            return order.index(a.kind) <= order.index(b.kind)
        return a.kind == b.kind
    try:
        return promote_types(a, b) == b.newbyteorder("=")
    except TypeError:
        return False


def issubdtype(a, b):
    left = a if isinstance(a, type) and issubclass(a, s.generic) else dtype(a).type
    right = b if isinstance(b, type) and issubclass(b, s.generic) else dtype(b).type
    return issubclass(left, right)


def isdtype(spec, kind):
    def valid(t):
        return isinstance(t, dtype) or isinstance(t, type) and issubclass(t, s.generic)

    if not valid(spec):
        raise TypeError("the first argument must be a NumPy dtype")
    dt = dtype(spec)
    if isinstance(kind, tuple):
        return any(isdtype(dt, k) for k in kind)
    if not isinstance(kind, str):
        if not valid(kind):
            raise TypeError("kind argument must be a dtype, a kind name, or a tuple")
        return dt == dtype(kind)
    groups = {
        "bool": "b",
        "signed integer": "i",
        "unsigned integer": "u",
        "integral": "iu",
        "real floating": "f",
        "complex floating": "c",
        "numeric": "iufc",
    }
    if kind not in groups:
        raise ValueError(f"{kind!r} is not a known kind name")
    return dt.kind in groups[kind]


class _Limits:
    def __class_getitem__(cls, item):
        from types import GenericAlias

        return GenericAlias(cls, item)


class iinfo(_Limits):
    def __repr__(self):
        return f"iinfo(min={self.min}, max={self.max}, dtype={self.dtype})"

    def __init__(self, spec):
        try:
            self.dtype = _as_dtype(spec)
        except TypeError as e:
            raise ValueError("expected an integer dtype") from e
        self.kind = self.dtype.kind
        if self.kind not in "iu":
            raise ValueError("expected an integer dtype")
        self.bits = 8 * self.dtype.itemsize
        self.min = -(1 << (self.bits - 1)) if self.kind == "i" else 0
        self.max = self.min + (1 << self.bits) - 1


class finfo(_Limits):
    _cache = {}

    def __new__(cls, spec):
        if spec is None:
            import warnings

            warnings.warn(
                "Passing None to finfo is deprecated. Use float instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            spec = float
        dt = _as_dtype(spec).component
        if dt.kind != "f":
            raise ValueError("expected a floating dtype")
        if dt not in cls._cache:
            result = object.__new__(cls)
            result._initialize(dt)
            cls._cache[dt] = result
        return cls._cache[dt]

    def __repr__(self):
        from ._printing import format_float_scientific

        digits = {16: 5, 32: 8, 64: 17, 128: self.precision + 2}[self.bits]
        upper = (
            format(self.max, f".{digits}g")
            if self.bits != 128
            else format_float_scientific(self.max)
        )
        return f"finfo(resolution={self.resolution:g}, min=-{upper}, max={upper}, dtype={self.dtype})"

    def __eq__(self, other):
        if not isinstance(other, finfo):
            return NotImplemented
        return self.nmant == other.nmant and self.iexp == other.iexp

    def __hash__(self):
        return hash((self.nmant, self.iexp))

    def _initialize(self, spec):
        self.dtype = _as_dtype(spec).component
        if self.dtype.kind != "f":
            raise ValueError("expected a floating dtype")
        self.bits = 8 * self.dtype.itemsize
        self.nmant, self.iexp, self.precision = {
            16: (10, 5, 3),
            32: (23, 8, 6),
            64: (52, 11, 15),
            128: (_extended.MANTISSA, 15, 18 if _extended.MANTISSA == 63 else 33),
        }[self.bits]
        self.nexp = self.iexp
        self.maxexp = 1 << (self.iexp - 1)
        self.minexp = 2 - self.maxexp
        self.machep = -self.nmant
        self.negep = self.machep - 1
        self.eps = rounded(2.0**self.machep, self.dtype.itemsize)
        self.epsneg = self.eps / 2
        if self.bits == 128:
            self.tiny = _extended.decode(
                _extended._pack(1, 1 << -self.minexp, self.nmant)
            )
            self.max = rounded(
                ((2 << self.nmant) - 1) << (self.maxexp - 1 - self.nmant), 16
            )
        else:
            self.tiny = 2.0**self.minexp
            self.max = (2.0 - self.eps) * 2.0 ** (self.maxexp - 1)
        # Keep the real scalar type so operations on these constants use
        # the corresponding precision and floating-point error policy.
        self.smallest_subnormal = self.dtype.scalar(self.tiny * self.eps)
        self.eps = self.dtype.scalar(self.eps)
        self.epsneg = self.dtype.scalar(self.epsneg)
        self.tiny = self.smallest_normal = self.dtype.scalar(self.tiny)
        self.min = self.dtype.scalar(-self.max)
        self.max = self.dtype.scalar(self.max)
        self.resolution = self.dtype.scalar(10.0**-self.precision)


def min_scalar_type(value):
    if hasattr(value, "ndim") and value.ndim:
        return value.dtype
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, bool):
        return dtype(bool)
    if isinstance(value, int):
        for size in (1, 2, 4, 8):
            dt = dtype(("u" if value >= 0 else "i") + str(size))
            limits = iinfo(dt)
            if limits.min <= value <= limits.max:
                return dt
        return dtype(object)
    if isinstance(value, float):
        if abs(value) < 65000 or value != value or abs(value) == float("inf"):
            return dtype("e")
        return dtype("f" if abs(value) < 3.4e38 else "d")
    if isinstance(value, complex):
        return dtype("F" if max(abs(value.real), abs(value.imag)) < 3.4e38 else "D")
    return infer_scalar(value)
