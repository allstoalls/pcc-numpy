"""Broadcast string operations over Python str and bytes values."""

import builtins
from ._array import asarray, ndarray
from ._selection import broadcast_arrays, _values
from ._ufunc import finish, _override, _MISSING
from ._core._exceptions import _UFuncNoLoopError


def _string_op(fn, *args, dtype=None, parts=False):
    arrays = broadcast_arrays(*args)
    arrays_shape = arrays[0].shape
    results = [fn(*row) for row in zip(*(_values(a) for a in arrays), strict=True)]
    if parts:
        return tuple(
            asarray([r[i] for r in results], dtype).reshape(arrays_shape)
            for i in range(3)
        )
    if dtype is object:
        out = ndarray(arrays_shape, object)
        for i, x in enumerate(results):
            out._storage[i] = x
        return out
    if not results and dtype is None:
        dtype = arrays[0].dtype
    return finish(asarray(results, dtype).reshape(arrays_shape))


def _vec_string(a, dtype, method, args=()):
    from ._dtype import dtype as descriptor

    a = asarray(a)
    dt = descriptor(dtype)
    if a.dtype.kind not in "SUT" or not isinstance(args, tuple):
        raise TypeError("string operation requires strings and a tuple of arguments")
    op = getattr(bytes if a.dtype.kind == "S" else str, method)

    def call(*values):
        result = op(*values)
        if isinstance(result, (bytes, str)) and dt.kind in "biufc":
            raise TypeError("invalid result type")
        return result

    return _string_op(call, a, *args, dtype=dt)


_ufunc_methods = {
    "strip",
    "lstrip",
    "rstrip",
    "count",
    "startswith",
    "endswith",
    "find",
    "rfind",
    "index",
    "rindex",
}
_join_methods = {"center", "ljust", "rjust"}


def _method(name):
    def method(a, *args, **kw):
        if name in _ufunc_methods:
            overridden = _override(method, "__call__", (a, *args), kw)
            if overridden is not _MISSING:
                return overridden
        dt = (
            bool
            if name.startswith("is") or name in ("startswith", "endswith")
            else int
            if name in ("find", "rfind", "index", "rindex", "count")
            else None
        )
        if name == "replace" and "count" in kw:
            args = (*args, kw.pop("count"))
        if name in _join_methods and "width" in kw:
            args = (*args, kw.pop("width"))
        while args and args[-1] is None:
            args = args[:-1]
        source = asarray(a)
        if source.dtype.kind not in "SUT":
            raise _UFuncNoLoopError(_expandtabs_length, [source.dtype, None, None])
        if name in ("isdecimal", "isnumeric") and source.dtype.kind == "S":
            raise TypeError("unicode operation on a bytes array")
        if name in ("encode", "decode") and not source.size:
            dt = "S1" if name == "encode" else "U1"
        if name in ("strip", "rstrip", "lstrip") and source.dtype.kind in "SU":
            dt = source.dtype
        if (dt is None or name in ("lstrip", "rstrip", "strip")) and name not in (
            "encode",
            "decode",
        ):
            for inp in (source, *args):
                t = getattr(inp, "dtype", None)
                if getattr(t, "kind", None) == "T":
                    dt = t
                    break

        def call(x, *rest):
            if not isinstance(x, (str, bytes)):
                if source.dtype.kind == "T" and source.dtype.nan_like():
                    if name.startswith("is") or name in ("startswith", "endswith"):
                        return False
                    if name in _join_methods or name in (
                        "replace",
                        "strip",
                        "rstrip",
                        "lstrip",
                        "zfill",
                    ):
                        return x
                raise ValueError("Cannot apply string operation to missing data")
            if name in _join_methods and len(rest) > 1:
                fill = rest[1]
                if len(fill) != 1:
                    raise TypeError(
                        "The fill character must be exactly one character long"
                    )
                if isinstance(x, bytes) and isinstance(fill, str):
                    rest = (rest[0], fill.encode("ascii"))
                if isinstance(x, str) and isinstance(fill, bytes):
                    rest = (rest[0], fill.decode("ascii"))
            if name == "replace" and isinstance(x, bytes):
                rest = tuple(
                    v.encode("ascii") if isinstance(v, str) else v for v in rest
                )
            if name in ("strip", "rstrip") and not rest and source.dtype.kind in "SU":
                zero = b"\0" if isinstance(x, bytes) else "\0"
                while x and (x[-1:] == zero or x[-1:].isspace()):
                    x = x[:-1]
            try:
                return getattr(x, name)(*rest, **kw)
            except ValueError:
                if name in ("index", "rindex"):
                    raise ValueError("substring not found") from None
                raise
            except OverflowError:
                if name == "expandtabs":
                    raise OverflowError("new string is too long") from None
                raise

        result = _string_op(
            call, a, *args, dtype=dt, parts=name in ("partition", "rpartition")
        )
        if (
            name not in ("encode", "decode")
            and isinstance(a, ndarray)
            and type(a) is not ndarray
            and isinstance(result, ndarray)
        ):
            return a.__array_wrap__(result)
        return result

    method.__name__ = method.__qualname__ = name
    return method


def _repeat(a, b, out, where, casting):
    from ._dtype import can_cast, dtype
    from ._selection import copyto
    import sys

    dt = a.dtype
    if out is None and dt.kind in "SU":
        count = max(0, int(b.max())) if b.size else 1
        if count * dt.itemsize > 2147483647:
            raise OverflowError("new string is too long")
        dt = dtype(
            dt.kind + str(max(1, count * dt.itemsize // (4 if dt.kind == "U" else 1)))
        )

    def repeat(s, n):
        if not isinstance(s, (str, bytes)):
            if dt.kind == "T" and dt.nan_like():
                return s
            raise TypeError("cannot repeat null strings")
        if n > sys.maxsize or n * len(s) > sys.maxsize:
            raise OverflowError("new string is too long")
        if out is not None and out.dtype.kind in "US" and s:
            n = min(n, out.itemsize // len(s) + 1)
        return s * n

    result = asarray(_string_op(repeat, a, b, dtype=dt), dtype=dt)
    if out is None and where is True:
        return finish(result)
    if out is None:
        out = ndarray(result.shape, dt)
    if not can_cast(dt, out.dtype, casting):
        raise TypeError("incompatible output dtype for string repetition")
    copyto(out, result, casting=casting, where=where)
    return out


def _binary(fn, dt):
    return lambda a, b: _string_op(fn, a, b, dtype=dt)


equal = _binary(lambda a, b: a == b, bool)
not_equal = _binary(lambda a, b: a != b, bool)
less = _binary(lambda a, b: a < b, bool)
greater = _binary(lambda a, b: a > b, bool)
less_equal = _binary(lambda a, b: a <= b, bool)
greater_equal = _binary(lambda a, b: a >= b, bool)


def multiply(a, i):
    b = asarray(i)
    if b.dtype.kind not in "iu":
        raise TypeError("unsupported type for string multiplication")
    return _repeat(asarray(a), b, None, True, "same_kind")


add = _binary(lambda a, b: a + b, None)


def mod(a, values):
    dt = asarray(values).dtype
    return _string_op(lambda fmt, value: fmt % dt.scalar(value), a, values)


def str_len(a):
    return _string_op(len, a, dtype=int)


def slice(a, start, stop=Ellipsis, step=None):
    source = asarray(a)
    if source.dtype.kind not in "SUT":
        raise _UFuncNoLoopError(_slice, [source.dtype, None, None, None, None])
    args = (start,) if stop is Ellipsis else (start, stop, step)
    for i, index in enumerate(args):
        if index is not None and asarray(index).dtype.kind not in "iu":
            raise TypeError(
                f"Cannot cast ufunc '_slice' input {i + 1} from {asarray(index).dtype!r} to dtype('int64')"
            )
    return _string_op(
        lambda x, *idx: x[builtins.slice(*idx)], a, *args, dtype=source.dtype
    )


_methods = "isalpha isdigit isspace isalnum islower isupper istitle isdecimal isnumeric find rfind index rindex count startswith endswith lstrip rstrip strip replace expandtabs center ljust rjust zfill partition rpartition upper lower swapcase capitalize title decode encode translate".split()
for _name in _methods:
    globals()[_name] = _method(_name)
__all__ = (
    _methods
    + "equal not_equal less greater less_equal greater_equal multiply add mod str_len slice".split()
)

from . import _ops
from ._ufunc import ufunc


class _StringPredicate(ufunc):
    def __init__(self, name):
        super().__init__(name, 1)
        self.__module__ = __name__

    @property
    def types(self):
        target = "l" if self.__name__ == "str_len" else "?"
        return [c + "->" + target for c in "SUT"]

    def __call__(self, x, out=None, *, where=True, **kwargs):
        from ._selection import copyto

        overridden = _override(self, "__call__", (x,), kwargs)
        if overridden is not _MISSING:
            return overridden
        a = asarray(x)
        if a.dtype.kind not in "SUT":
            raise TypeError("expected string dtype")
        name = self.__name__
        if (
            name == "str_len"
            and a.dtype.kind == "T"
            and any(not isinstance(x, str) for x in _values(a))
        ):
            raise ValueError("cannot take the length of a null string")
        result = asarray(
            _string_op(len, a, dtype=int) if name == "str_len" else _method(name)(a)
        )
        if isinstance(out, tuple):
            out = out[0]
        if out is None and where is True:
            return result[()]
        if out is None:
            out = ndarray(result.shape, result.dtype)
        copyto(out, result, where=where)
        return out


for _name in "isalnum isalpha isdecimal isdigit islower isnumeric isspace istitle isupper str_len".split():
    globals()[_name] = _StringPredicate(_name)
for _name in "equal not_equal greater greater_equal less less_equal add".split():
    globals()[_name] = getattr(_ops, _name)


class _ExpandTabsLength(ufunc):
    def reduce(self, array, *args, **kw):
        raise _UFuncNoLoopError(self, [asarray(array).dtype, None, None])

    def __call__(self, a, tabsize=8):
        return _string_op(lambda x, n: len(x.expandtabs(n)), a, tabsize, dtype=int)


_expandtabs_length = _ExpandTabsLength("_expandtabs_length", 2)
_slice = ufunc("_slice", 4)

from ._dispatch import install as _install_dispatch

_install_dispatch(
    globals(),
    "center capitalize decode encode expandtabs ljust lower mod multiply partition rjust rpartition swapcase title translate upper zfill".split(),
)


def __dir__():
    return sorted(set(__all__) | {key for key in globals() if key.startswith("__")})
