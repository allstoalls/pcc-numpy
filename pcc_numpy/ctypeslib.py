"""CPU buffer interchange with standard-library ctypes objects."""

# Adapted from NumPy 2.4.4, numpy/ctypeslib/_ctypeslib.py.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause. See licenses/NUMPY.txt.
import ctypes
import sys

from ._array import asarray
from ._core import multiarray as mu
from ._dtype import dtype as descriptor

np = sys.modules[__package__]
__all__ = [
    "load_library",
    "ndpointer",
    "c_intp",
    "as_ctypes",
    "as_array",
    "as_ctypes_type",
]

c_intp = ctypes.c_ssize_t
_types = {
    "b1": ctypes.c_bool,
    "i1": ctypes.c_int8,
    "u1": ctypes.c_uint8,
    "i2": ctypes.c_int16,
    "u2": ctypes.c_uint16,
    "i4": ctypes.c_int32,
    "u4": ctypes.c_uint32,
    "i8": ctypes.c_int64,
    "u8": ctypes.c_uint64,
    "f4": ctypes.c_float,
    "f8": ctypes.c_double,
}


def _layout_type(dt, record_buffer):
    if dt.fields:
        fields = []
        offset = 0
        for i, name in enumerate(dt.names):
            t, start = dt.fields[name][:2]
            if start < offset:
                raise ValueError("overlapping fields")
            if start > offset:
                fields.append((f"_pad{i}", ctypes.c_char * (start - offset)))
            fields.append((name, _layout_type(t, record_buffer)))
            offset = start + t.itemsize
        if offset < dt.itemsize:
            fields.append(("_tail", ctypes.c_char * (dt.itemsize - offset)))
        return type(
            "struct",
            (ctypes.Structure,),
            {"_layout_": "ms", "_pack_": 1, "_fields_": fields},
        )
    if dt.subdtype:
        t = _layout_type(dt.base, record_buffer)
        for d in dt.shape[::-1]:
            t = t * d
        return t
    if record_buffer:
        if dt.kind in "mM" or dt.hasobject:
            raise BufferError("record field cannot be represented by a buffer")
        if dt.kind == "U":
            return _layout_type(descriptor(dt.byteorder + "u4"), True) * (
                dt.itemsize // 4
            )
        if dt.kind in "SV":
            return ctypes.c_char * dt.itemsize
    t = _types.get(dt.kind + str(dt.itemsize))
    if t is None:
        raise NotImplementedError("no matching ctypes scalar")
    return t.__ctype_be__ if dt.order == "big" else t.__ctype_le__


def _record_buffer(dt, raw, offset, shape, readonly):
    """Use a stdlib structure to carry record boundaries and own the export."""
    try:
        layout = _layout_type(dt, record_buffer=True)
    except (NotImplementedError, ValueError) as exc:
        raise BufferError("unsupported record layout") from exc
    if issubclass(layout, ctypes.Array):
        # The bytes of an opaque void scalar form one element.
        layout = type("record", (ctypes.Structure,), {"_fields_": [("data", layout)]})
    if ctypes.sizeof(layout) != dt.itemsize:
        raise BufferError("record layout does not match its storage")
    for length in reversed(shape):
        layout = layout * length
    if memoryview(raw).readonly:
        obj = layout.from_buffer_copy(raw, offset)
        readonly = True
    else:
        obj = layout.from_buffer(raw, offset)
    export = memoryview(obj)
    return export.toreadonly() if readonly else export


def as_ctypes(obj):
    a = asarray(obj)
    if not a.flags.c_contiguous or a._storage.readonly:
        raise TypeError("expected writable C-order storage")
    t = as_ctypes_type(a.dtype)
    for d in a.shape[::-1]:
        t = t * d
    out = t.from_buffer(
        a._storage.raw, a._storage.offset + a._offset * a._storage.pitch
    )
    out._array_owner = a
    return out


# numpy/ctypeslib/_ctypeslib.py
_ndptr_base = ctypes.c_void_p


def _num_fromflags(flaglist):
    num = 0
    for val in flaglist:
        num += mu._flagdict[val]
    return num


_flagnames = [
    "C_CONTIGUOUS",
    "F_CONTIGUOUS",
    "ALIGNED",
    "WRITEABLE",
    "OWNDATA",
    "WRITEBACKIFCOPY",
]


def _flags_fromnum(num):
    res = []
    for key in _flagnames:
        value = mu._flagdict[key]
        if num & value:
            res.append(key)
    return res


class _ndptr(_ndptr_base):
    @classmethod
    def from_param(cls, obj):
        if not isinstance(obj, np.ndarray):
            raise TypeError("argument must be an ndarray")
        if cls._dtype_ is not None and obj.dtype != cls._dtype_:
            raise TypeError(f"array must have data type {cls._dtype_}")
        if cls._ndim_ is not None and obj.ndim != cls._ndim_:
            raise TypeError("array must have %d dimension(s)" % cls._ndim_)
        if cls._shape_ is not None and obj.shape != cls._shape_:
            raise TypeError(f"array must have shape {str(cls._shape_)}")
        if cls._flags_ is not None and ((obj.flags.num & cls._flags_) != cls._flags_):
            raise TypeError(f"array must have flags {_flags_fromnum(cls._flags_)}")
        return obj.ctypes


class _concrete_ndptr(_ndptr):
    """
    Like _ndptr, but with `_shape_` and `_dtype_` specified.

    Notably, this means the pointer has enough information to reconstruct
    the array, which is not generally true.
    """

    def _check_retval_(self):
        """
        This method is called when this class is used as the .restype
        attribute for a shared-library function, to automatically wrap the
        pointer into an array.
        """
        return self.contents

    @property
    def contents(self):
        """
        Get an ndarray viewing the data pointed to by this pointer.

        This mirrors the `contents` attribute of a normal ctypes pointer
        """
        full_dtype = np.dtype((self._dtype_, self._shape_))
        full_ctype = ctypes.c_char * full_dtype.itemsize
        buffer = ctypes.cast(self, ctypes.POINTER(full_ctype)).contents
        return np.frombuffer(buffer, dtype=full_dtype).squeeze(axis=0)


# Factory for an array-checking class with from_param defined for
# use with ctypes argtypes mechanism
_pointer_type_cache = {}


def ndpointer(dtype=None, ndim=None, shape=None, flags=None):
    """
    Array-checking restype/argtypes.

    An ndpointer instance is used to describe an ndarray in restypes
    and argtypes specifications.  This approach is more flexible than
    using, for example, ``POINTER(c_double)``, since several restrictions
    can be specified, which are verified upon calling the ctypes function.
    These include data type, number of dimensions, shape and flags.  If a
    given array does not satisfy the specified restrictions,
    a ``TypeError`` is raised.

    Parameters
    ----------
    dtype : data-type, optional
        Array data-type.
    ndim : int, optional
        Number of array dimensions.
    shape : tuple of ints, optional
        Array shape.
    flags : str or tuple of str
        Array flags; may be one or more of:

        - C_CONTIGUOUS / C / CONTIGUOUS
        - F_CONTIGUOUS / F / FORTRAN
        - OWNDATA / O
        - WRITEABLE / W
        - ALIGNED / A
        - WRITEBACKIFCOPY / X

    Returns
    -------
    klass : ndpointer type object
        A type object, which is an ``_ndtpr`` instance containing
        dtype, ndim, shape and flags information.

    Raises
    ------
    TypeError
        If a given array does not satisfy the specified restrictions.

    Examples
    --------
    >>> clib.somefunc.argtypes = [np.ctypeslib.ndpointer(dtype=np.float64,
    ...                                                  ndim=1,
    ...                                                  flags='C_CONTIGUOUS')]
    ... #doctest: +SKIP
    >>> clib.somefunc(np.array([1, 2, 3], dtype=np.float64))
    ... #doctest: +SKIP

    """

    # normalize dtype to dtype | None
    if dtype is not None:
        dtype = np.dtype(dtype)

    # normalize flags to int | None
    num = None
    if flags is not None:
        if isinstance(flags, str):
            flags = flags.split(",")
        elif isinstance(flags, (int, np.integer)):
            num = flags
            flags = _flags_fromnum(num)
        elif isinstance(flags, mu.flagsobj):
            num = flags.num
            flags = _flags_fromnum(num)
        if num is None:
            try:
                flags = [x.strip().upper() for x in flags]
            except Exception as e:
                raise TypeError("invalid flags specification") from e
            num = _num_fromflags(flags)

    # normalize shape to tuple | None
    if shape is not None:
        try:
            shape = tuple(shape)
        except TypeError:
            # single integer -> 1-tuple
            shape = (shape,)

    cache_key = (dtype, ndim, shape, num)

    try:
        return _pointer_type_cache[cache_key]
    except KeyError:
        pass

    # produce a name for the new type
    if dtype is None:
        name = "any"
    elif dtype.names is not None:
        name = str(id(dtype))
    else:
        name = dtype.str
    if ndim is not None:
        name += "_%dd" % ndim
    if shape is not None:
        name += "_" + "x".join(str(x) for x in shape)
    if flags is not None:
        name += "_" + "_".join(flags)

    if dtype is not None and shape is not None:
        base = _concrete_ndptr
    else:
        base = _ndptr

    klass = type(
        f"ndpointer_{name}",
        (base,),
        {"_dtype_": dtype, "_shape_": shape, "_ndim_": ndim, "_flags_": num},
    )
    _pointer_type_cache[cache_key] = klass
    return klass


def _ctype_ndarray(element_type, shape):
    """Create an ndarray of the given element type and shape"""
    for dim in shape[::-1]:
        element_type = dim * element_type
        # prevent the type name include np.ctypeslib
        element_type.__module__ = None
    return element_type


def _get_scalar_type_map():
    """
    Return a dictionary mapping native endian scalar dtype to ctypes types
    """
    ct = ctypes
    simple_types = [
        ct.c_byte,
        ct.c_short,
        ct.c_int,
        ct.c_long,
        ct.c_longlong,
        ct.c_ubyte,
        ct.c_ushort,
        ct.c_uint,
        ct.c_ulong,
        ct.c_ulonglong,
        ct.c_float,
        ct.c_double,
        ct.c_bool,
    ]
    return {np.dtype(ctype): ctype for ctype in simple_types}


_scalar_type_map = _get_scalar_type_map()


def _ctype_from_dtype_scalar(dtype):
    # swapping twice ensure that `=` is promoted to <, >, or |
    dtype_with_endian = dtype.newbyteorder("S").newbyteorder("S")
    dtype_native = dtype.newbyteorder("=")
    try:
        ctype = _scalar_type_map[dtype_native]
    except KeyError:
        raise NotImplementedError(f"Converting {dtype!r} to a ctypes type") from None

    if dtype_with_endian.byteorder == ">":
        ctype = ctype.__ctype_be__
    elif dtype_with_endian.byteorder == "<":
        ctype = ctype.__ctype_le__

    return ctype


def _ctype_from_dtype_subarray(dtype):
    element_dtype, shape = dtype.subdtype
    ctype = _ctype_from_dtype(element_dtype)
    return _ctype_ndarray(ctype, shape)


def _ctype_from_dtype_structured(dtype):
    # extract offsets of each field
    field_data = []
    for name in dtype.names:
        field_dtype, offset = dtype.fields[name][:2]
        field_data.append((offset, name, _ctype_from_dtype(field_dtype)))

    # ctypes doesn't care about field order
    field_data = sorted(field_data, key=lambda f: f[0])

    if len(field_data) > 1 and all(offset == 0 for offset, _, _ in field_data):
        # union, if multiple fields all at address 0
        size = 0
        _fields_ = []
        for offset, name, ctype in field_data:
            _fields_.append((name, ctype))
            size = max(size, ctypes.sizeof(ctype))

        # pad to the right size
        if dtype.itemsize != size:
            _fields_.append(("", ctypes.c_char * dtype.itemsize))

        # we inserted manual padding, so always `_pack_`
        return type(
            "union",
            (ctypes.Union,),
            {
                "_fields_": _fields_,
                "_layout_": "ms",
                "_pack_": 1,
                "__module__": None,
            },
        )
    else:
        last_offset = 0
        _fields_ = []
        for offset, name, ctype in field_data:
            padding = offset - last_offset
            if padding < 0:
                raise NotImplementedError("Overlapping fields")
            if padding > 0:
                _fields_.append(("", ctypes.c_char * padding))

            _fields_.append((name, ctype))
            last_offset = offset + ctypes.sizeof(ctype)

        padding = dtype.itemsize - last_offset
        if padding > 0:
            _fields_.append(("", ctypes.c_char * padding))

        # we inserted manual padding, so always `_pack_`
        return type(
            "struct",
            (ctypes.Structure,),
            {
                "_fields_": _fields_,
                "_layout_": "ms",
                "_pack_": 1,
                "__module__": None,
            },
        )


def _ctype_from_dtype(dtype):
    if dtype.fields is not None:
        return _ctype_from_dtype_structured(dtype)
    elif dtype.subdtype is not None:
        return _ctype_from_dtype_subarray(dtype)
    else:
        return _ctype_from_dtype_scalar(dtype)


def as_ctypes_type(dtype):
    r"""
    Convert a dtype into a ctypes type.

    Parameters
    ----------
    dtype : dtype
        The dtype to convert

    Returns
    -------
    ctype
        A ctype scalar, union, array, or struct

    Raises
    ------
    NotImplementedError
        If the conversion is not possible

    Notes
    -----
    This function does not losslessly round-trip in either direction.

    ``np.dtype(as_ctypes_type(dt))`` will:

    - insert padding fields
    - reorder fields to be sorted by offset
    - discard field titles

    ``as_ctypes_type(np.dtype(ctype))`` will:

    - discard the class names of `ctypes.Structure`\ s and
      `ctypes.Union`\ s
    - convert single-element `ctypes.Union`\ s into single-element
      `ctypes.Structure`\ s
    - insert padding fields

    Examples
    --------
    Converting a simple dtype:

    >>> dt = np.dtype('int8')
    >>> ctype = np.ctypeslib.as_ctypes_type(dt)
    >>> ctype
    <class 'ctypes.c_byte'>

    Converting a structured dtype:

    >>> dt = np.dtype([('x', 'i4'), ('y', 'f4')])
    >>> ctype = np.ctypeslib.as_ctypes_type(dt)
    >>> ctype
    <class 'struct'>

    """
    return _ctype_from_dtype(np.dtype(dtype))


def as_array(obj, shape=None):
    """
    Create a numpy array from a ctypes array or POINTER.

    The numpy array shares the memory with the ctypes object.

    The shape parameter must be given if converting from a ctypes POINTER.
    The shape parameter is ignored if converting from a ctypes array

    Examples
    --------
    Converting a ctypes integer array:

    >>> import ctypes
    >>> ctypes_array = (ctypes.c_int * 5)(0, 1, 2, 3, 4)
    >>> np_array = np.ctypeslib.as_array(ctypes_array)
    >>> np_array
    array([0, 1, 2, 3, 4], dtype=int32)

    Converting a ctypes POINTER:

    >>> import ctypes
    >>> buffer = (ctypes.c_int * 5)(0, 1, 2, 3, 4)
    >>> pointer = ctypes.cast(buffer, ctypes.POINTER(ctypes.c_int))
    >>> np_array = np.ctypeslib.as_array(pointer, (5,))
    >>> np_array
    array([0, 1, 2, 3, 4], dtype=int32)

    """
    if isinstance(obj, ctypes._Pointer):
        # convert pointers to an array of the desired shape
        if shape is None:
            raise TypeError(
                "as_array() requires a shape argument when called on a pointer"
            )
        p_arr_type = ctypes.POINTER(_ctype_ndarray(obj._type_, shape))
        obj = ctypes.cast(obj, p_arr_type).contents

    return np.asarray(obj)


def load_library(libname, loader_path):
    """Resolve an explicitly requested library relative to a file or directory."""
    from pathlib import Path
    from importlib.machinery import EXTENSION_SUFFIXES
    import os

    base = Path(os.fsdecode(loader_path)).resolve()
    if not base.is_dir():
        base = base.parent
    name = os.fsdecode(libname)
    for ext in ("", *EXTENSION_SUFFIXES, ".so", ".dylib", ".dll"):
        target = base / (name + ext)
        if target.is_file():
            return ctypes.cdll[str(target)]
    raise OSError(f"no file with expected extension for {name}")


def _buffer_address(buf):
    if memoryview(buf).readonly:
        from ._buffer import PyBuffer

        info = PyBuffer()
        ctypes.pythonapi.PyObject_GetBuffer(
            ctypes.py_object(buf), ctypes.byref(info), 0
        )
        try:
            start = info.buf
        finally:
            ctypes.pythonapi.PyBuffer_Release(ctypes.byref(info))
    else:
        start = ctypes.addressof(ctypes.c_char.from_buffer(buf))
    return start


class _ArrayCTypes:
    def __init__(self, a):
        from ._core import _internal

        self._ctypes = _internal.ctypes or _internal._missing_ctypes()
        self._array = a
        self.shape = self.shape_as(c_intp)
        self.strides = self.strides_as(c_intp)

    @property
    def data(self):
        a = self._array
        if not a.nbytes:
            return 0
        buf = a._storage.raw
        if hasattr(buf, "export_records"):
            if a._storage.path or a._storage.columns is not None:
                raise TypeError(
                    "cannot expose object fields as a contiguous pointer table"
                )
            buf = buf.export_records()
        elif isinstance(buf, list):
            if a.dtype.kind != "O" or not hasattr(buf, "pointers"):
                raise TypeError("array has no packed pointer table")
            buf = buf.pointers()
        start = _buffer_address(buf)
        return start + a._storage.offset + a._offset * a._storage.pitch

    def data_as(self, obj):
        p = ctypes.cast(self.data, obj)
        p._array = self._array
        return p

    def shape_as(self, obj):
        return (
            (obj * self._array.ndim)(*self._array.shape) if self._array.ndim else None
        )

    def strides_as(self, obj):
        return (
            (obj * self._array.ndim)(*self._array.strides) if self._array.ndim else None
        )

    @property
    def _as_parameter_(self):
        return self.data_as(ctypes.c_void_p)


def __dir__():
    return sorted(
        set(__all__) | {"ctypes"} | {key for key in globals() if key.startswith("__")}
    )
