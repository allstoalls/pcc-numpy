# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause


import warnings

from .. import ndarray, generic, object_, dtype, sctypeDict
from . import sctypes


# numpy/_core/_dtype.py
_kind_to_stem = {
    "u": "uint",
    "i": "int",
    "c": "complex",
    "f": "float",
    "b": "bool",
    "V": "void",
    "O": "object",
    "M": "datetime",
    "m": "timedelta",
    "S": "bytes",
    "U": "str",
}


def _kind_name(dtype):
    try:
        return _kind_to_stem[dtype.kind]
    except KeyError as e:
        raise RuntimeError(
            f"internal dtype error, unknown kind {dtype.kind!r}"
        ) from None


# numpy/_core/numerictypes.py
def issubclass_(arg1, arg2):
    """Determine if a class is a subclass of a second class."""
    try:
        return issubclass(arg1, arg2)
    except TypeError:
        return False


def maximum_sctype(t):

    # Deprecated in NumPy 2.0, 2023-07-11
    warnings.warn(
        "`maximum_sctype` is deprecated. Use an explicit dtype like int64 "
        "or float64 instead. (deprecated in NumPy 2.0)",
        DeprecationWarning,
        stacklevel=2,
    )

    g = obj2sctype(t)
    if g is None:
        return t
    t = g
    base = _kind_name(dtype(t))
    if base in sctypes:
        return sctypes[base][-1]
    else:
        return t


def issctype(rep):

    if not isinstance(rep, (type, dtype)):
        return False
    try:
        res = obj2sctype(rep)
        if res and res != object_:
            return True
        else:
            return False
    except Exception:
        return False


def obj2sctype(rep, default=None):

    # prevent abstract classes being upcast
    if isinstance(rep, type) and issubclass(rep, generic):
        return rep
    # extract dtype from arrays
    if isinstance(rep, ndarray):
        return rep.dtype.type
    # fall back on dtype to convert
    try:
        res = dtype(rep)
    except Exception:
        return default
    else:
        return res.type


def sctype2char(sctype):

    sctype = obj2sctype(sctype)
    if sctype is None:
        raise ValueError("unrecognized type")
    if sctype not in sctypeDict.values():
        # for compatibility
        raise KeyError(sctype)
    return dtype(sctype).char


def __getattr__(name):
    if name in sctypeDict:
        return sctypeDict[name]
    raise AttributeError(name)
