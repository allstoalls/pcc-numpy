# Adapted from NumPy 2.4.4, numpy/_core/defchararray.py. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Legacy character-array helpers."""

from . import strings as _s
from ._array import ndarray, array as narray, asarray as asnarray
from ._scalars import bytes_, character, str_
from . import stack as _stack
from .strings import (
    multiply as strings_multiply,
    partition as strings_partition,
    rpartition as strings_rpartition,
)
from .strings import (
    add,
    mod,
    capitalize,
    center,
    count,
    decode,
    encode,
    endswith,
    expandtabs,
    find,
    index,
    isalnum,
    isalpha,
    isdigit,
    islower,
    isspace,
    istitle,
    isupper,
    ljust,
    lower,
    lstrip,
    replace,
    rfind,
    rindex,
    rjust,
    rstrip,
    startswith,
    strip,
    swapcase,
    title,
    translate,
    upper,
    zfill,
    isnumeric,
    isdecimal,
)


for _name in _s.__all__:
    if _name != "slice":
        globals()[_name] = getattr(_s, _name)


def _split(name):
    def method(a, *args, **kw):
        while args and args[-1] is None:
            args = args[:-1]

        def split_one(value, *values):
            if not isinstance(value, (str, bytes)):
                raise TypeError("expected a string")
            return getattr(value, name)(*values, **kw)

        return _s._string_op(split_one, a, *args, dtype=object)

    method.__name__ = method.__qualname__ = name
    return method


split = _split("split")
rsplit = _split("rsplit")
splitlines = _split("splitlines")


def join(sep, seq):
    return _s._string_op(lambda s, v: s.join(v), sep, seq)


def compare_chararrays(a, b, cmp, rstrip):
    if rstrip:
        a, b = _s.rstrip(a), _s.rstrip(b)
    return {
        "==": _s.equal,
        "!=": _s.not_equal,
        "<": _s.less,
        ">": _s.greater,
        "<=": _s.less_equal,
        ">=": _s.greater_equal,
    }[cmp](a, b)


def multiply(a, i):

    try:
        return strings_multiply(a, i)
    except TypeError:
        raise ValueError("Can only multiply by integers")


def partition(a, sep):

    return _stack(strings_partition(a, sep), axis=-1)


def rpartition(a, sep):

    return _stack(strings_rpartition(a, sep), axis=-1)


class chararray(ndarray):
    """Legacy string views trim trailing whitespace on scalar access."""

    def __init__(
        self,
        shape,
        itemsize=1,
        unicode=False,
        buffer=None,
        offset=0,
        strides=None,
        order="C",
    ):
        dt = ("U" if unicode else "S") + str(itemsize)
        text = buffer if isinstance(buffer, str) else None
        super().__init__(
            shape,
            dt,
            buffer=None if text is not None else buffer,
            offset=offset,
            strides=strides,
            order=order or "C",
        )
        if text is not None:
            self[...] = text

    def _view(self, *args, **kwargs):
        view = super()._view(*args, **kwargs)
        if isinstance(view, chararray):
            view._base = self
        return view

    def __array_wrap__(self, arr, context=None, return_scalar=False):
        if arr.dtype.char in "SUbc":
            return arr.view(type(self))
        return arr

    def __array_finalize__(self, obj):
        if self.dtype.char not in "VSUbc":
            raise ValueError("Can only create a chararray from string data.")

    def __getitem__(self, obj):
        val = ndarray.__getitem__(self, obj)
        if isinstance(val, character):
            return val.rstrip()
        return val

    def __eq__(self, other):
        return equal(self, other)

    def __ne__(self, other):
        return not_equal(self, other)

    def __ge__(self, other):
        return greater_equal(self, other)

    def __le__(self, other):
        return less_equal(self, other)

    def __gt__(self, other):
        return greater(self, other)

    def __lt__(self, other):
        return less(self, other)

    def __add__(self, other):
        return add(self, other)

    def __radd__(self, other):
        return add(other, self)

    def __mul__(self, i):
        return asarray(multiply(self, i))

    def __rmul__(self, i):
        return asarray(multiply(self, i))

    def __mod__(self, i):
        return asarray(mod(self, i))

    def __rmod__(self, other):
        return NotImplemented

    def capitalize(self):
        return asarray(capitalize(self))

    def center(self, width, fillchar=" "):
        return asarray(center(self, width, fillchar))

    def count(self, sub, start=0, end=None):
        return count(self, sub, start, end)

    def decode(self, encoding=None, errors=None):
        return decode(self, encoding, errors)

    def encode(self, encoding=None, errors=None):
        return encode(self, encoding, errors)

    def endswith(self, suffix, start=0, end=None):
        return endswith(self, suffix, start, end)

    def expandtabs(self, tabsize=8):
        return asarray(expandtabs(self, tabsize))

    def find(self, sub, start=0, end=None):
        return find(self, sub, start, end)

    def index(self, sub, start=0, end=None):
        return index(self, sub, start, end)

    def isalnum(self):
        return isalnum(self)

    def isalpha(self):
        return isalpha(self)

    def isdigit(self):
        return isdigit(self)

    def islower(self):
        return islower(self)

    def isspace(self):
        return isspace(self)

    def istitle(self):
        return istitle(self)

    def isupper(self):
        return isupper(self)

    def join(self, seq):
        return join(self, seq)

    def ljust(self, width, fillchar=" "):
        return asarray(ljust(self, width, fillchar))

    def lower(self):
        return asarray(lower(self))

    def lstrip(self, chars=None):
        return lstrip(self, chars)

    def partition(self, sep):
        return asarray(partition(self, sep))

    def replace(self, old, new, count=None):
        return replace(self, old, new, count if count is not None else -1)

    def rfind(self, sub, start=0, end=None):
        return rfind(self, sub, start, end)

    def rindex(self, sub, start=0, end=None):
        return rindex(self, sub, start, end)

    def rjust(self, width, fillchar=" "):
        return asarray(rjust(self, width, fillchar))

    def rpartition(self, sep):
        return asarray(rpartition(self, sep))

    def rsplit(self, sep=None, maxsplit=None):
        return rsplit(self, sep, maxsplit)

    def rstrip(self, chars=None):
        return rstrip(self, chars)

    def split(self, sep=None, maxsplit=None):
        return split(self, sep, maxsplit)

    def splitlines(self, keepends=None):
        return splitlines(self, keepends)

    def startswith(self, prefix, start=0, end=None):
        return startswith(self, prefix, start, end)

    def strip(self, chars=None):
        return strip(self, chars)

    def swapcase(self):
        return asarray(swapcase(self))

    def title(self):
        return asarray(title(self))

    def translate(self, table, deletechars=None):
        return asarray(translate(self, table, deletechars))

    def upper(self):
        return asarray(upper(self))

    def zfill(self, width):
        return asarray(zfill(self, width))

    def isnumeric(self):
        return isnumeric(self)

    def isdecimal(self):
        return isdecimal(self)


def array(obj, itemsize=None, copy=True, unicode=None, order=None):

    if isinstance(obj, (bytes, str)):
        if unicode is None:
            if isinstance(obj, str):
                unicode = True
            else:
                unicode = False

        if itemsize is None:
            itemsize = len(obj)
        shape = len(obj) // itemsize

        return chararray(
            shape, itemsize=itemsize, unicode=unicode, buffer=obj, order=order
        )

    if isinstance(obj, (list, tuple)):
        # Keep nested object arrays on the object-to-ASCII conversion path.
        has_objects = any(
            isinstance(row, ndarray) and row.dtype.kind == "O" for row in obj
        )
        obj = asnarray(obj, dtype=object if has_objects else None)

    if isinstance(obj, ndarray) and issubclass(obj.dtype.type, character):
        # If we just have a vanilla chararray, create a chararray
        # view around it.
        if not isinstance(obj, chararray):
            obj = obj.view(chararray)

        if itemsize is None:
            itemsize = obj.itemsize
            # itemsize is in 8-bit chars, so for Unicode, we need
            # to divide by the size of a single Unicode character,
            # which for NumPy is always 4
            if issubclass(obj.dtype.type, str_):
                itemsize //= 4

        if unicode is None:
            if issubclass(obj.dtype.type, str_):
                unicode = True
            else:
                unicode = False

        if unicode:
            dtype = str_
        else:
            dtype = bytes_

        if order is not None:
            obj = asnarray(obj, order=order)
        if (
            copy
            or (itemsize != obj.itemsize)
            or (not unicode and isinstance(obj, str_))
            or (unicode and isinstance(obj, bytes_))
        ):
            obj = obj.astype((dtype, int(itemsize)))
        return obj

    if isinstance(obj, ndarray) and issubclass(obj.dtype.type, object):
        if itemsize is None:
            # Since no itemsize was specified, convert the input array to
            # a list so the ndarray constructor will automatically
            # determine the itemsize for us.
            obj = obj.tolist()
            # Fall through to the default case

    if unicode:
        dtype = str_
    else:
        dtype = bytes_

    if itemsize is None:
        val = narray(obj, dtype=dtype, order=order or "K", subok=True)
    else:
        val = narray(obj, dtype=(dtype, itemsize), order=order or "K", subok=True)
    return val.view(chararray)


def asarray(obj, itemsize=None, unicode=None, order=None):

    return array(obj, itemsize, copy=False, unicode=unicode, order=order)


__all__ = [
    k for k in _s.__all__ if k != "slice"
] + "join split rsplit splitlines compare_chararrays chararray array asarray".split()


def _comparison(name):
    def compare(x1, x2):
        return asnarray(getattr(_s, name)(_s.rstrip(x1), _s.rstrip(x2)))

    compare.__name__ = compare.__qualname__ = name
    return compare


equal = _comparison("equal")
not_equal = _comparison("not_equal")
greater = _comparison("greater")
greater_equal = _comparison("greater_equal")
less = _comparison("less")
less_equal = _comparison("less_equal")


compare_chararrays.__text_signature__ = "(a1, a2, cmp, rstrip)"


def __dir__():
    return sorted(set(__all__) | {key for key in globals() if key.startswith("__")})
