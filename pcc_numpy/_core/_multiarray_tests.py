"""Pure Python sequence, identity, argument and extended integer test helpers."""

from operator import index as _index


_UNSET = object()


def npy_cabs(z):
    from .._elementary import hypot

    return z.dtype.component.scalar(hypot(z.real.item(), z.imag.item()))


def npy_carg(z):
    from .._elementary import atan2

    return z.dtype.component.scalar(atan2(z.imag.item(), z.real.item()))


def _scalar_math(name):
    from .._loops import compute

    def apply(value):
        return value.dtype.scalar(compute(name, value.item(), None, value.dtype, set()))

    apply.__name__ = "npy_" + name
    return apply


npy_log10 = _scalar_math("log10")
npy_cosh = _scalar_math("cosh")
npy_sinh = _scalar_math("sinh")
npy_tan = _scalar_math("tan")
npy_tanh = _scalar_math("tanh")


def run_scalar_intp_converter(obj):
    import sys

    try:
        values = (_index(obj),)
    except TypeError:
        try:
            items = iter(obj)
        except TypeError:
            raise TypeError(
                f"expected a sequence of integers or a single integer, got '{obj}'"
            ) from None
        values = tuple(map(_index, items))
    if any(v > sys.maxsize or v < -sys.maxsize - 1 for v in values):
        raise ValueError("Maximum allowed dimension exceeded")
    return values


def run_scalar_intp_from_sequence(obj):
    values = run_scalar_intp_converter(obj)
    if len(values) != 1:
        raise ValueError("expected a single dimension")
    return values


def test_nditer_too_large(arrays, axis, mode):
    """Check the iteration domain after an optional axis removal."""
    import sys
    from .._layout import size_of
    from .._selection import broadcast_shapes

    shape = broadcast_shapes(*(a.shape for a in arrays))
    if axis >= 0:
        shape = shape[:axis] + shape[axis + 1 :]
    if mode != 7 and size_of(shape) > sys.maxsize:
        raise ValueError("iterator is too large")


def array_indexing(mode, array, index, value=_UNSET, /):
    """Exercise the sequence protocol with a single integer index."""
    key = _index(index)
    if mode == 0:
        return array[key]
    if mode != 1:
        raise ValueError("unknown indexing mode")
    if value is _UNSET:
        raise ValueError("cannot delete array elements")
    array[key] = value


def identityhash_tester(key_length, sequence, *, replace=False):
    """Store all but the last pair by identity and look up the final key."""
    if not 1 <= _index(key_length) < 64:
        raise ValueError("invalid identity key length")
    pairs = tuple(sequence)
    table = {}
    # Keep all objects alive while their ids serve as keys.
    for i, pair in enumerate(pairs):
        if type(pair) is not tuple or len(pair) != 2:
            raise TypeError("expected a pair")
        key, value = pair
        if type(key) is not tuple or len(key) != key_length:
            raise TypeError("incorrect key tuple")
        ids = tuple(map(id, key))
        if i == len(pairs) - 1:
            return table.get(ids)
        if not replace and ids in table:
            raise RuntimeError("identity key already present")
        table[ids] = value


# The extended arithmetic used by overlap detection is a signed magnitude
# (128 magnitude bits plus the sign). Python int can represent it exactly.
_MAGNITUDE = (1 << 128) - 1


def extint_to_64(value):
    x = _index(value)
    if not -(1 << 63) <= x < 1 << 63:
        raise OverflowError("outside signed int64")
    return x


def extint_to_128(value):
    x = _index(value)
    if abs(x) > _MAGNITUDE:
        raise OverflowError("magnitude exceeds 128 bits")
    return x


def extint_safe_binop(a, b, op):
    from operator import add, sub, mul

    operation = {1: add, 2: sub, 3: mul}.get(op)
    if operation is None:
        raise ValueError("invalid operation")
    return extint_to_64(operation(extint_to_64(a), extint_to_64(b)))


def extint_mul_64_64(a, b):
    return extint_to_64(a) * extint_to_64(b)


def extint_add_128(a, b):
    return extint_to_128(extint_to_128(a) + extint_to_128(b))


def extint_sub_128(a, b):
    return extint_to_128(extint_to_128(a) - extint_to_128(b))


def extint_neg_128(a):
    return -extint_to_128(a)


def extint_shl_128(a):
    x = extint_to_128(a)
    y = (abs(x) << 1) & _MAGNITUDE
    return -y if x < 0 else y


def extint_shr_128(a):
    x = extint_to_128(a)
    return -((-x) >> 1) if x < 0 else x >> 1


def extint_gt_128(a, b):
    return extint_to_128(a) > extint_to_128(b)


def extint_divmod_128_64(a, b):
    a, b = extint_to_128(a), extint_to_64(b)
    q, r = divmod(abs(a), abs(b))
    return (-q if (a < 0) != (b < 0) else q, -r if a < 0 else r)


def extint_floordiv_128_64(a, b):
    return extint_to_128(a) // extint_to_64(b)


def extint_ceildiv_128_64(a, b):
    return -(-extint_to_128(a) // extint_to_64(b))


def _int_argument(value):
    try:
        x = _index(value)
    except TypeError:
        raise TypeError(
            f"integer argument expected, got {type(value).__name__}"
        ) from None
    if not -(1 << 31) <= x < 1 << 31:
        raise OverflowError("integer argument out of range")
    return x


def argparse_example_function(*args, **kwargs):
    """Validate a positional-only int, a required value, and an optional value."""
    if not args:
        raise TypeError("missing required positional argument 0")
    if len(args) > 3:
        raise TypeError(
            f"takes from 2 to 3 positional arguments but {len(args)} were given"
        )
    _int_argument(args[0])
    for key in kwargs:
        if key not in ("arg2", "arg3"):
            raise TypeError(f"got an unexpected keyword argument {str(key)!r}")
        pos = int(key[-1]) - 1
        if pos < len(args):
            raise TypeError(f"given by name ('{key}') and position (position {pos})")
    if len(args) < 2 and "arg2" not in kwargs:
        raise TypeError("missing required argument 'arg2' (pos 1)")


def threaded_argparse_example_function(*, arg1, arg2):
    _int_argument(arg1)


class _Converter:
    """String-to-enum argument conversion without descriptor binding."""

    def __init__(self, values, *, prefix=False, default=None):
        self.values = values
        self.prefix = prefix
        self.default = default

    def __call__(self, value):
        if value is None and self.default is not None:
            return "NPY_" + self.default
        if not isinstance(value, (str, bytes)):
            if type(value) is int and value in self.values:
                return "NPY_" + self.values[value]
            raise TypeError("expected a string or bytes")
        text = value.decode("ascii", "replace") if isinstance(value, bytes) else value
        key = text[:1].lower() if self.prefix else text
        if key not in self.values:
            raise ValueError(f"invalid argument (got {value!r})")
        return "NPY_" + self.values[key]


run_byteorder_converter = _Converter(
    {
        "b": "BIG",
        ">": "BIG",
        "l": "LITTLE",
        "<": "LITTLE",
        "n": "NATIVE",
        "=": "NATIVE",
        "i": "IGNORE",
        "|": "IGNORE",
        "s": "SWAP",
    },
    prefix=True,
)
run_sortkind_converter = _Converter(
    {"q": "QUICKSORT", "h": "HEAPSORT", "m": "STABLESORT", "s": "STABLESORT"},
    prefix=True,
    default="HEAPSORT",
)
run_selectkind_converter = _Converter({"introselect": "INTROSELECT"})
run_searchside_converter = _Converter({"left": "SEARCHLEFT", "right": "SEARCHRIGHT"})
run_order_converter = _Converter(
    {"a": "ANYORDER", "c": "CORDER", "f": "FORTRANORDER", "k": "KEEPORDER"},
    prefix=True,
    default="FORTRANORDER",
)
run_clipmode_converter = _Converter(
    {
        "clip": "CLIP",
        "wrap": "WRAP",
        "raise": "RAISE",
        0: "CLIP",
        1: "WRAP",
        2: "RAISE",
    },
    default="RAISE",
)
run_casting_converter = _Converter(
    {k: k.upper() + "_CASTING" for k in ("no", "equiv", "safe", "same_kind", "unsafe")}
)


class _Dimensions:
    def __call__(self, value):
        values = (
            (value,)
            if hasattr(value, "__index__") and not getattr(value, "ndim", 0)
            else tuple(value)
        )
        if len(values) > 64:
            raise ValueError("too many dimensions")
        dims = tuple(_index(i) for i in values)
        if any(not -(1 << 63) <= n < 1 << 63 for n in dims):
            raise ValueError("dimension out of range")
        return dims


run_intp_converter = _Dimensions()


def create_custom_field_dtype(blueprint, scalar_type, error_path, /):
    """Construct an independent one-object record descriptor for protocol tests."""
    from .._dtype import dtype

    if not isinstance(blueprint, dtype) or not isinstance(scalar_type, type):
        raise TypeError("expected a dtype and a scalar class")
    if (
        blueprint.kind != "V"
        or not blueprint.hasobject
        or len(blueprint.names or ()) != 1
        or blueprint.itemsize != dtype(object).itemsize
    ):
        raise ValueError("expected one object field in a void dtype")
    mode = _index(error_path)
    if mode not in (0, 1, 2):
        raise ValueError("unknown descriptor construction mode")
    # The upstream test deliberately omits fields or supplies an invalid
    # descriptor class. Validate the equivalent Python construction inputs.
    fields = None if mode == 1 else blueprint.fields
    descriptor_type = scalar_type if mode == 2 else type(blueprint)
    if not fields:
        raise ValueError("object-containing records must specify fields")
    if not issubclass(descriptor_type, dtype):
        raise RuntimeError("invalid descriptor class")
    result = dtype(blueprint, copy=True)
    result.type = scalar_type
    return result


def fromstring_null_term_c_api(data):
    from .._io import fromstring

    if not isinstance(data, bytes):
        raise TypeError("expected bytes")
    return fromstring(data.partition(b"\0")[0], sep=" ")


def solve_diophantine(
    A, U, b, max_work=-1, simplify=False, require_ub_nontrivial=False
):
    from .._overlap import _combined, _solve

    terms = [(_index(a), _index(u)) for a, u in zip(A, U, strict=True)]
    if require_ub_nontrivial:
        b = sum(a * u // 2 for a, u in terms)
    elif simplify:
        terms = _combined(terms, b)
    return _solve(
        terms, _index(b), budget=_index(max_work), distinct=require_ub_nontrivial
    )


def internal_overlap(a, max_work=-1):
    from .._overlap import internal_overlap as check

    if max_work < -2:
        raise ValueError("Invalid value for max_work")
    return check(a, _index(max_work))


def get_buffer_info(obj, flags):
    from .._array import ndarray
    from .._layout import c_strides
    from .._scalars import generic

    if isinstance(obj, generic):
        if "WRITABLE" in flags:
            raise BufferError("scalar buffer is readonly")
        if "FORMAT" not in flags:
            return (), ()
    elif isinstance(obj, ndarray):
        if "WRITABLE" in flags and not obj.flags.writeable:
            raise ValueError("buffer source array is read-only")
        if "FORMAT" in flags and getattr(obj.dtype.type, "_object_scalar", False):
            raise ValueError("user-defined dtype has no buffer format")
        for flag, ok in (
            ("C_CONTIGUOUS", obj.flags.c_contiguous),
            ("SIMPLE", obj.flags.c_contiguous),
            ("F_CONTIGUOUS", obj.flags.f_contiguous),
            ("ANY_CONTIGUOUS", obj.flags.forc),
        ):
            if flag in flags and not ok:
                raise ValueError("array does not satisfy the requested contiguity")
        if "F_CONTIGUOUS" in flags:
            return obj.shape, tuple(
                s * obj.itemsize for s in c_strides(obj.shape[::-1])[::-1]
            )
        if "FORMAT" not in flags:
            if "C_CONTIGUOUS" in flags:
                return obj.shape, tuple(s * obj.itemsize for s in c_strides(obj.shape))
            return obj.shape, obj.strides
    view = memoryview(obj)
    return view.shape, view.strides


def corrupt_or_fix_bufferinfo(obj):
    """Exercise validation of the exporter's cached layout without touching memory."""
    if getattr(obj, "_buffer_info", None) is _UNSET:
        del obj._buffer_info
    else:
        obj._buffer_info = _UNSET


def get_c_wrapping_array(writeable):
    """An empty, non-owning view whose exporter cannot restore write access."""
    from .._array import ndarray

    result = ndarray(0, int, buffer=bytearray())
    result._base = None
    result._external_data = True
    if not writeable:
        result.setflags(write=False)
    return result


def npy_ensurenocopy(obj):
    from .._array import asarray

    return asarray(obj, copy=False)


def IsPythonScalar(value):
    return isinstance(value, (bool, int, float, complex, bytes, str))


def npy_import_entry_point(entry_point):
    from importlib import import_module

    module, _, path = entry_point.rpartition(":")
    obj = import_module(module or __package__.rpartition(".")[0])
    for name in path.split("."):
        obj = getattr(obj, name)
    return obj


def test_as_c_array(value, *indices):
    from .. import ascontiguousarray

    a = ascontiguousarray(value, dtype=float)
    if not 1 <= a.ndim <= 3 or len(indices) != a.ndim:
        raise ValueError("expected one index per dimension")
    return float(a[indices])


def npy_create_writebackifcopy(a):
    if a.flags.c_contiguous:
        return a
    if not a.flags.writeable:
        raise ValueError("assignment destination is read-only")
    temp = a.copy(order="C")
    temp._writebackifcopy = True
    temp._base = a
    temp._saved_storage = a._storage
    a._storage = a._storage.toreadonly()
    return temp


def npy_discard(temp):
    if temp.flags.writebackifcopy:
        temp.base._storage = temp._saved_storage
        del temp._saved_storage
        temp._writebackifcopy = False
        temp._base = None


def npy_resolve(temp):
    if temp.flags.writebackifcopy:
        owner = temp.base
        npy_discard(temp)
        owner[...] = temp


def npy_abuse_writebackifcopy(a):
    import warnings

    temp = npy_create_writebackifcopy(a)
    if temp.flags.writebackifcopy:
        try:
            warnings.warn(
                "WRITEBACKIFCOPY detected in array_dealloc",
                RuntimeWarning,
                stacklevel=2,
            )
        finally:
            npy_resolve(temp)


def incref_elide(a):
    owned = a.copy(order="K")
    return owned, owned + owned


def incref_elide_l(items):
    return items[4] + items[4]


def npy_char_deprecation():
    raise ValueError("NPY_CHAR is no longer supported")


def get_struct_alignments():
    """Obtain host ABI sizes independently of our structured dtype layout."""
    import ctypes

    class Pair(ctypes.Structure):
        _fields_ = [("real", ctypes.c_float), ("imag", ctypes.c_float)]

    class BytePair(ctypes.Structure):
        _fields_ = [("head", ctypes.c_uint8), ("tail", Pair)]

    class WordPair(ctypes.Structure):
        _fields_ = [("head", ctypes.c_uint32), ("tail", Pair)]

    class Nested(ctypes.Structure):
        _fields_ = [("head", ctypes.c_uint8), ("tail", BytePair)]

    return [
        (ctypes.alignment(t), ctypes.sizeof(t)) for t in (BytePair, WordPair, Nested)
    ]


def _neighborhood(a, bounds, fill, mode, origin):
    from .. import empty, ndindex

    if len(bounds) != 2 * a.ndim or mode not in range(5):
        raise ValueError("invalid neighborhood bounds or padding mode")
    low = bounds[::2]
    shape = tuple(
        stop - start + 1 for start, stop in zip(low, bounds[1::2], strict=True)
    )
    result = empty(shape, dtype=a.dtype)
    for cell in ndindex(shape):
        source = []
        for axis, length in enumerate(a.shape):
            p = origin[axis] + low[axis] + cell[axis]
            if p < 0 or p >= length:
                if mode < 3:
                    result[cell] = fill if mode == 2 else mode
                    break
                if not length:
                    raise ValueError("cannot wrap an empty axis")
                if mode == 3:
                    p %= length
                else:
                    p %= 2 * length
                    if p >= length:
                        p = 2 * length - p - 1
            source.append(p)
        else:
            result[cell] = a[tuple(source)]
    return result


def test_neighborhood_iterator(a, bounds, fill, mode, start=0):
    from .. import asarray, ndindex

    a = asarray(a)
    return [
        _neighborhood(a, bounds, fill, mode, center)
        for i, center in enumerate(ndindex(a.shape))
        if i >= start
    ]


def test_neighborhood_iterator_oob(a, outer, mode, inner, inner_mode):
    from .. import asarray, ndindex

    a = asarray(a)
    if len(outer) != 2 * a.ndim:
        raise ValueError("expected a pair of bounds per dimension")
    # The inner iterator can visit the entire original array even if the
    # first iterator visits only part of it. Pad its full reachable extent.
    lo = tuple(min(0, p) for p in outer[::2])
    hi = tuple(max(n - 1, end) for n, end in zip(a.shape, outer[1::2], strict=True))
    extent = [edge for pair in zip(lo, hi, strict=True) for edge in pair]
    padded = _neighborhood(a, extent, 0, mode, (0,) * a.ndim)
    shape = tuple(
        stop - start + 1 for start, stop in zip(outer[::2], outer[1::2], strict=True)
    )
    results = []
    for index in ndindex(shape):
        center = tuple(
            p + start - left
            for p, start, left in zip(index, outer[::2], lo, strict=True)
        )
        results.append(_neighborhood(padded, inner, 0, inner_mode, center))
    return results


def get_all_cast_information():
    """Describe supported Python cast pairs for the diagnostic table.

    These flags describe Python loops. The compiled extension reports its
    own registry and may have different signatures and execution flags.
    """
    from .. import dtype, typecodes
    from ._multiarray_umath import _get_castingimpl

    descriptors = {type(dtype(code)): dtype(code) for code in typecodes["All"]}
    entries = []
    for source, a in descriptors.items():
        for target, b in descriptors.items():
            method = _get_castingimpl(source, target)
            try:
                level, _, _ = method._resolve_descriptors((a, b))
            except (ValueError, TypeError):
                continue
            if level < 0:
                continue
            entries.append(
                {
                    "from": source,
                    "to": target,
                    # Resolution includes a numeric-loop flag above the cast level.
                    "casting": level & ~64,
                    "legacy": source._legacy and target._legacy and not level & 64,
                    "requires_pyapi": True,
                    "supports_unaligned": method._supports_unaligned,
                    "no_floatingpoint_errors": a == b
                    or a.kind in "biu"
                    and b.kind in "biu",
                }
            )
    return entries
