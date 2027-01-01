# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import builtins
import operator
import sys
from ._array import asarray, iscomplexobj, zeros
from ._construction import asanyarray
from ._manipulation import imag
from ._ops import isnan
from ._ufunc import finish

np = sys.modules[__package__]
__version__ = "0.1.0a0"
e = 2.718281828459045
euler_gamma = 0.5772156649015329
little_endian = sys.byteorder == "little"
typecodes = {
    "Character": "c",
    "Integer": "bhilqnp",
    "UnsignedInteger": "BHILQNP",
    "Float": "efdg",
    "Complex": "FDG",
    "AllInteger": "bBhHiIlLqQnNpP",
    "AllFloat": "efdgFDG",
    "Datetime": "Mm",
    "All": "?bhilqnpBHILQNPefdgFDGSUVOMm",
}
ScalarType = (int, float, complex, bool, bytes, str, memoryview) + tuple(
    getattr(np, k)
    for k in "bool_ complex64 complex128 clongdouble float16 float32 float64 longdouble int8 int16 int32 int64 longlong datetime64 timedelta64 object_ bytes_ str_ uint8 uint16 uint32 uint64 ulonglong void".split()
)
sctypeDict = {
    k: getattr(np, k)
    for k in "bool float16 float32 float64 longdouble complex64 complex128 clongdouble bytes_ str_ void object_ datetime64 timedelta64 int8 byte uint8 ubyte int16 short uint16 ushort int32 intc uint32 uintc int64 long uint64 ulong longlong ulonglong intp uintp double cdouble single csingle half bool_ int_ uint".split()
}
sctypeDict.update(
    {
        "float": np.float64,
        "complex": np.complex128,
        "object": np.object_,
        "bytes": np.bytes_,
        "a": np.bytes_,
        "int": np.int_,
        "str": np.str_,
        "unicode": np.str_,
    }
)


def array_equiv(a1, a2):
    try:
        a, b = np.broadcast_arrays(a1, a2)
    except (ValueError, TypeError):
        return False
    return bool(np.all(a == b))


def round(a, decimals=0, out=None):
    a = asarray(a)
    decimals = operator.index(decimals)
    if a.dtype.kind == "b" and decimals:
        raise TypeError("scaled rounding cannot write a boolean result")
    result = np.empty_like(a, np.float16 if a.dtype.kind == "b" else a.dtype, order="K")
    component = a.real.dtype if a.dtype.kind == "c" else result.dtype
    if a.dtype.kind not in "biufc":
        raise TypeError("unsupported dtype for rounding")

    def rounded(x):
        if a.dtype.kind in "biu":
            return builtins.round(x, decimals)
        if not np._elementary.finite(x) or abs(decimals) > 308:
            return x
        scale = 10.0 ** abs(decimals)
        v = x * scale if decimals >= 0 else x / scale
        # Store the scaled value at the input precision before rounding ties.
        v = component.convert(v, casting=True)
        if not np._elementary.finite(v):
            return v
        y = builtins.round(v, 0)
        return y / scale if decimals >= 0 else y * scale

    for i, x in zip(
        np._selection._positions(result, a.shape), np._selection._values(a), strict=True
    ):
        v = (
            complex(rounded(x.real), rounded(x.imag))
            if isinstance(x, complex)
            else rounded(x)
        )
        result._storage[i] = result.dtype.convert(v, casting=True)
    if out is not None and out.shape != result.shape and out.size == result.size:
        result = result.reshape(out.shape)
    return finish(result, out)


def around(a, decimals=0, out=None):
    return round(a, decimals, out)


def clip(
    a,
    a_min=np._NoValue,
    a_max=np._NoValue,
    out=None,
    *,
    min=np._NoValue,
    max=np._NoValue,
    **kwargs,
):

    if a_min is np._NoValue and a_max is np._NoValue:
        a_min = None if min is np._NoValue else min
        a_max = None if max is np._NoValue else max
    elif a_min is np._NoValue:
        raise TypeError("clip() missing 1 required positional argument: 'a_min'")
    elif a_max is np._NoValue:
        raise TypeError("clip() missing 1 required positional argument: 'a_max'")
    elif min is not np._NoValue or max is not np._NoValue:
        raise ValueError(
            "Passing `min` or `max` keyword argument when "
            "`a_min` and `a_max` are provided is forbidden."
        )

    return _clip(asanyarray(a), a_min, a_max, out=out, **kwargs)


def _clip(a, min=None, max=None, out=None, **kwargs):
    if "casting" in kwargs:
        if not isinstance(kwargs["casting"], str):
            raise TypeError("casting must be a string")
        if kwargs["casting"] not in ("no", "equiv", "safe", "same_kind", "unsafe"):
            raise ValueError(
                "casting must be one of 'no', 'equiv', 'safe', 'same_kind', or 'unsafe'"
            )
    if a.dtype.kind in "iu":
        # If min/max is a Python integer, deal with out-of-bound values here.
        # (This enforces NEP 50 rules as no value based promotion is done.)
        if type(min) is int and min <= np.iinfo(a.dtype).min:
            min = None
        if type(max) is int and max >= np.iinfo(a.dtype).max:
            max = None

    if min is None and max is None:
        # return identity
        return np.positive(a, out=out, **kwargs)
    elif min is None:
        return np.minimum(a, max, out=out, **kwargs)
    elif max is None:
        return np.maximum(a, min, out=out, **kwargs)
    else:
        dt = kwargs.get("dtype")
        if dt is None:
            lower_dt = asanyarray(min) if isinstance(min, (tuple, list)) else min
            upper_dt = asanyarray(max) if isinstance(max, (tuple, list)) else max
            dt = np.result_type(a, lower_dt, upper_dt)
        lower = np.maximum(a, min, dtype=dt, casting=kwargs.get("casting", "same_kind"))
        return np.minimum(lower, max, out=out, **kwargs)


_typecodes_by_elsize = "GDFgdfQqLlIiHhBb?"
_namefromtype = {
    "S1": "character",
    "?": "bool",
    "b": "signed char",
    "B": "unsigned char",
    "h": "short",
    "H": "unsigned short",
    "i": "integer",
    "I": "unsigned integer",
    "l": "long integer",
    "L": "unsigned long integer",
    "q": "long long integer",
    "Q": "unsigned long long integer",
    "f": "single precision",
    "d": "double precision",
    "g": "long precision",
    "F": "complex single precision",
    "D": "complex double precision",
    "G": "complex long double precision",
    "S": "string",
    "U": "unicode",
    "V": "void",
    "O": "object",
}
array_type = [
    [np.float16, np.float32, np.float64, np.longdouble],
    [None, np.complex64, np.complex128, np.clongdouble],
]
array_precision = {
    np.float16: 0,
    np.float32: 1,
    np.float64: 2,
    np.longdouble: 3,
    np.complex64: 1,
    np.complex128: 2,
    np.clongdouble: 3,
}


# numpy/lib/_type_check_impl.py
def mintypecode(typechars, typeset="GDFgdf", default="d"):
    """Return the smallest type code that can represent the inputs."""
    typecodes = (isinstance(t, str) and t or asarray(t).dtype.char for t in typechars)
    intersection = {t for t in typecodes if t in typeset}
    if not intersection:
        return default
    if "F" in intersection and "d" in intersection:
        return "D"
    return min(intersection, key=_typecodes_by_elsize.index)


def real_if_close(a, tol=100):
    """Return the real part when every imaginary part is close to zero."""
    a = asanyarray(a)
    type_ = a.dtype.type
    if not issubclass(type_, np.complexfloating):
        return a
    if tol > 1:
        f = np.finfo(type_)
        tol = f.eps * tol
    if np.all(np.absolute(a.imag) < tol):
        a = a.real
    return a


def iscomplex(x):
    """Returns a bool array, where True if input element is complex."""
    ax = asanyarray(x)
    if issubclass(ax.dtype.type, np.complexfloating):
        return ax.imag != 0
    res = zeros(ax.shape, bool)
    return res[()]


def isreal(x):
    """Returns a bool array, where True if input element is real."""
    return imag(x) == 0


def common_type(*arrays):
    """Return a scalar type which is common to the input arrays."""
    is_complex = False
    precision = 0
    for a in arrays:
        t = a.dtype.type
        if iscomplexobj(a):
            is_complex = True
        if issubclass(t, np.integer):
            p = 2
        else:
            p = array_precision.get(t)
            if p is None:
                raise TypeError("can't get common type for non-numeric array")
        precision = max(precision, p)
    if is_complex:
        return array_type[1][precision]
    else:
        return array_type[0][precision]


def typename(char):
    """Return a description for the given data type code."""
    return _namefromtype[char]


def nan_to_num(x, copy=True, nan=0.0, posinf=None, neginf=None):
    """Replace NaN and infinities with finite values."""
    x = np.array(x, subok=True, copy=copy)
    xtype = x.dtype.type
    isscalar = x.ndim == 0
    if not issubclass(xtype, np.inexact):
        return x[()] if isscalar else x
    iscomplex = issubclass(xtype, np.complexfloating)
    dest = (x.real, x.imag) if iscomplex else (x,)
    maxf, minf = _getmaxmin(x.real.dtype)
    if posinf is not None:
        maxf = posinf
    if neginf is not None:
        minf = neginf
    for d in dest:
        idx_nan = isnan(d)
        idx_posinf = isposinf(d)
        idx_neginf = isneginf(d)
        np.copyto(d, nan, where=idx_nan)
        np.copyto(d, maxf, where=idx_posinf)
        np.copyto(d, minf, where=idx_neginf)
    return x[()] if isscalar else x


def _getmaxmin(t):

    f = np.finfo(t)
    return (f.max, f.min)


# numpy/lib/_ufunclike_impl.py
def isposinf(x, out=None):
    """Test element-wise for positive infinity, return result as bool array."""
    is_inf = np.isinf(x)
    try:
        signbit = ~np.signbit(x)
    except TypeError as e:
        dtype = np.asanyarray(x).dtype
        raise TypeError(
            f"This operation is not supported for {dtype} values because it would be ambiguous."
        ) from e
    else:
        return np.logical_and(is_inf, signbit, out)


def isneginf(x, out=None):
    """Test element-wise for negative infinity, return result as bool array."""
    is_inf = np.isinf(x)
    try:
        signbit = np.signbit(x)
    except TypeError as e:
        dtype = np.asanyarray(x).dtype
        raise TypeError(
            f"This operation is not supported for {dtype} values because it would be ambiguous."
        ) from e
    else:
        return np.logical_and(is_inf, signbit, out)


def fix(x, out=None):
    """Round to nearest integer towards zero."""
    return np.trunc(x, out=out)
