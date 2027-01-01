"""Device, buffer and file operations shared by array subclasses."""

import operator
import sys

from ._layout import normalize_shape, offsets
from ._dtype import dtype as descriptor
from ._storage import Buffer


def _restore_array_values(shape, dt, order, values):
    """Rebuild object slots directly, without reinterpreting lists as axes."""
    from ._array import ndarray

    a = ndarray(shape, dt, order=order)
    for i, value in zip(offsets(shape, a._strides, 0), values, strict=True):
        a._storage[i] = value
    return a


class _ArrayData(tuple):
    """Preserve the Python provider when an interface dictionary is copied."""

    def __new__(cls, owner, readonly):
        value = super().__new__(cls, (owner.ctypes.data, readonly))
        value.owner = owner
        return value


class _ArrayInterface(dict):
    """Keep local storage alive while the exported dictionary is in use."""

    def __init__(self, owner, **fields):
        super().__init__(fields)
        self.owner = owner


class ArrayMethods:
    def __dlpack_device__(self, /):
        return (1, 0)

    def __dlpack__(
        self, /, *, stream=None, max_version=None, dl_device=None, copy=None
    ):
        from ._interop import export

        return export(
            self, stream=stream, max_version=max_version, dl_device=dl_device, copy=copy
        )

    def __buffer__(self, flags, /):
        """Expose live storage to memoryview on Python 3.12 and later."""
        # Object memoryviews borrow the owner's read-only pointer table.
        # Keep the references alive even after the original name goes away.
        if (
            self.dtype.kind == "O"
            and self.flags.c_contiguous
            and hasattr(self._storage.raw, "pointers")
        ):
            import ctypes

            if flags & 1:
                raise BufferError(
                    "object references cannot be written through a memoryview"
                )
            pointers = (ctypes.py_object * self.size).from_buffer(
                self._storage.raw.pointers(), self._offset * self.itemsize
            )
            from ._interop import _object_exports

            pointers._array_owner = self
            _object_exports[ctypes.addressof(pointers)] = self
            return memoryview(pointers).toreadonly()
        if self.dtype.hasobject:
            raise BufferError("dtype cannot be represented by a Python memoryview")
        if getattr(self, "_warn_on_write", False) and not flags & 1:
            return self.copy().data.toreadonly()
        if sys.version_info >= (3, 12):
            from ._buffer import export

            return export(self, flags)
        if self._storage.typed is None and self.dtype.kind not in "USV":
            raise BufferError("dtype cannot be represented by a Python memoryview")
        if self.dtype.fields is not None and self.flags.c_contiguous:
            from .ctypeslib import _record_buffer

            data = self._storage
            if flags & 1 and data.readonly:
                raise BufferError("array is read-only")
            if not isinstance(data.raw, list):
                return _record_buffer(
                    self.dtype,
                    data.raw,
                    data.offset + self._offset * data.pitch,
                    self.shape,
                    data.readonly,
                )
        view = self.data
        if flags & 1 and view.readonly:
            raise BufferError("array is read-only")
        return view

    def __array_namespace__(self, /, *, api_version=None):
        if api_version is not None and not isinstance(api_version, str):
            raise ValueError(
                "Only None and strings are allowed as the Array API version"
            )
        if api_version not in (
            None,
            "2021.12",
            "2022.12",
            "2023.12",
            "2024.12",
        ):
            raise ValueError(
                f'Version "{api_version}" of the Array API Standard is not supported.'
            )
        return sys.modules[__package__]

    def __copy__(self, /):
        return self.copy(order="K")

    def __deepcopy__(self, memo, /):
        from copy import deepcopy

        result = self.copy(order="K")
        memo[id(self)] = result
        if result.dtype.hasobject:
            for index in range(result.size):
                result._storage[index] = deepcopy(result._storage[index], memo)
        return result

    @property
    def device(self):
        return "cpu"

    @device.setter
    def device(self, value):
        raise AttributeError("attribute 'device' of 'ndarray' objects is not writable")

    def to_device(self, device, /, *, stream=None):
        if stream is not None:
            raise ValueError("The stream argument in to_device() is not supported")
        if device != "cpu":
            raise ValueError(
                f'Device not understood. Only "cpu" is allowed, but received: {device}'
            )
        return self

    @property
    def mT(self):
        if self.ndim < 2:
            raise ValueError("matrix transpose with ndim < 2 is undefined")
        return self.swapaxes(-2, -1)

    @property
    def __array_struct__(self):
        from ._interop import array_struct

        return array_struct(self)

    @property
    def __array_interface__(self):
        if isinstance(self._storage.raw, list) and not hasattr(
            self._storage.raw, "pointers"
        ):
            raise AttributeError("object references have no packed buffer")
        try:
            fields = self.dtype.descr
        except ValueError:
            fields = [("", self.dtype.str)]
        return _ArrayInterface(
            self,
            version=3,
            shape=self.shape,
            strides=None if self.flags.c_contiguous else self.strides,
            descr=fields,
            typestr=self.dtype.str,
            data=_ArrayData(
                self,
                self._storage.readonly
                or getattr(self, "_warn_on_write", False)
                or self.dtype.hasobject
                or self.dtype.kind == "T",
            ),
        )

    @property
    def ctypes(self):
        if getattr(self._storage, "unbacked", False):
            raise BufferError("view would exceed the array buffer")
        from .ctypeslib import _ArrayCTypes

        return _ArrayCTypes(self)

    @property
    def data(self):
        if getattr(self._storage, "unbacked", False):
            raise BufferError("view would exceed the array buffer")
        if self.dtype.hasobject:
            raise TypeError("object storage has no raw buffer")
        start = self._offset * self._storage.pitch + self._storage.offset
        raw = memoryview(self._storage.raw).cast("B")
        if self._storage.readonly:
            raw = raw.toreadonly()
        if self._storage.typed is not None and self.ndim == 1 and self._strides[0]:
            v = self._storage.typed[self._offset :: self._strides[0]][: self.size]
            return v.toreadonly() if self._storage.readonly else v
        if not self.flags.c_contiguous:
            raise BufferError(
                "Python memoryviews require a contiguous multidimensional buffer"
            )
        v = raw[start : start + self.nbytes]
        if self._storage.typed is not None and self.size:
            return v.cast(self._storage.typed.format, shape=self.shape)
        return v

    def getfield(self, /, dtype, offset=0):
        dt = descriptor(dtype)
        offset = operator.index(offset)
        if offset < 0 or dt.itemsize + offset > self.itemsize:
            raise ValueError("field exceeds itemsize")
        if dt.hasobject or self.dtype.hasobject:
            raise TypeError("cannot reinterpret object fields")
        return self._field(dt, offset)

    def setfield(self, /, val, dtype, offset=0):
        self.getfield(dtype, offset)[...] = val

    def setflags(self, /, write=None, align=None, uic=None):
        if uic:
            raise ValueError("cannot set writeback-if-copy")
        if align and not self.flags.aligned and getattr(self, "_aligned", True):
            raise ValueError("array is not aligned")
        if align is not None:
            self._aligned = bool(align)
        if write is not None:
            self._warn_on_write = False
            data = self._storage
            if write and (
                getattr(data, "unbacked", False)
                or (data.readonly and getattr(self, "_external_data", False))
                or (hasattr(self.base, "flags") and not self.base.flags.writeable)
                or not self.dtype.hasobject
                and memoryview(data.raw).readonly
            ):
                raise ValueError("cannot make storage writable")
            self._storage = Buffer(
                self.dtype, 0, data.raw, data.offset, data.pitch, not write
            )

    def byteswap(self, /, inplace=False):
        a = self if inplace else self.copy("K")
        if a._storage.readonly:
            raise ValueError("array is read-only")

        def swap(start, t):
            if t.fields:
                for part, off in t._field_layout():
                    swap(start + off, part)
            elif t.subdtype:
                for k in range(0, t.itemsize, t.base.itemsize):
                    swap(start + k, t.base)
            elif t.kind not in "bSOVT":
                width = 4 if t.kind == "U" else t.component.itemsize
                for i in range(start, start + t.itemsize, width):
                    buf = a._storage.raw
                    buf[i : i + width] = bytes(buf[i : i + width])[::-1]

        for i in offsets(a.shape, a._strides, a._offset):
            swap(a._storage.offset + i * a._storage.pitch, a.dtype)
        return a

    def resize(self, /, *new_shape, refcheck=True):
        import weakref
        from ._array import zeros

        if not isinstance(refcheck, (bool, int)):
            raise TypeError("refcheck must be a boolean")
        if not new_shape or (len(new_shape) == 1 and new_shape[0] is None):
            return
        if len(new_shape) == 1:
            new_shape = new_shape[0]
        shape = normalize_shape(new_shape)
        if not self.flags.c_contiguous and not self.flags.f_contiguous:
            raise ValueError("resize requires a contiguous array")
        from ._layout import size_of

        if self.itemsize and size_of(shape) != self.size:
            # CPython 3.14 borrows function arguments in optimized frames.
            limit = 1 if sys.version_info >= (3, 14) else 3
            if (
                self.base is not None
                or weakref.getweakrefcount(self)
                or (refcheck and sys.getrefcount(self) > limit)
            ):
                raise ValueError(
                    "cannot resize an array with references. It is possible that this is a false positive."
                )
        order = "F" if self.flags.f_contiguous and not self.flags.c_contiguous else "C"
        other = zeros(shape, self.dtype, order)
        if self.itemsize and other.size != self.size:
            for k in range(min(self.size, other.size)):
                other._storage[k] = self._storage[k]
            self._storage = other._storage
        self._shape, self._strides = other.shape, other._strides

    def __reduce_ex__(self, protocol, /):
        from ._array import ndarray

        if (
            protocol >= 5
            and type(self) is ndarray
            and self.dtype.itemsize
            and not self.dtype.hasobject
            and self.dtype.kind not in "TmM"
            and self._storage.pitch == self.itemsize
            and not isinstance(self._storage.raw, list)
        ):
            from pickle import PickleBuffer
            from ._core.numeric import _frombuffer

            axes = tuple(
                sorted(range(self.ndim), key=self._strides.__getitem__, reverse=True)
            )
            if not self.flags.forc and not self.transpose(axes).flags.c_contiguous:
                return self.__reduce__()
            start = self._storage.offset + self._offset * self.itemsize
            data = memoryview(self._storage.raw).cast("B")[start : start + self.nbytes]
            if self._storage.readonly:
                data = data.toreadonly()
            if not self.flags.forc:
                physical = tuple(self.shape[i] for i in axes)
                inverse = tuple(axes.index(i) for i in range(self.ndim))
                return _frombuffer, (
                    PickleBuffer(data),
                    self.dtype,
                    physical,
                    "K",
                    inverse,
                )
            return _frombuffer, (
                PickleBuffer(data),
                self.dtype,
                self.shape,
                "F" if self.flags.fnc else "C",
            )
        return self.__reduce__()

    def __setstate__(self, state, /):
        if isinstance(state, dict):
            # Subclass reducers can return a constructed array followed by
            # Python attributes instead of the legacy raw-data tuple.
            self.__dict__.update(state)
            return
        if len(state) == 4:
            state = (0, *state)
        version, shape, dt, fortran, data = state
        if version not in (0, 1):
            raise ValueError("unsupported array pickle version")
        order = "F" if fortran else "C"
        if isinstance(data, list):
            result = _restore_array_values(shape, dt, order, data)
        else:
            from ._core.multiarray import _reconstruct

            result = _reconstruct(shape, dt, order, data)
        self.__dict__.update(result.__dict__)

    def __reduce__(self, /):
        from ._array import array, ndarray

        if (
            type(self) is ndarray
            and not self.dtype.hasobject
            and self.dtype.kind != "T"
        ):
            from ._core.multiarray import _reconstruct

            order = "F" if self.flags.fnc else "C"
            return _reconstruct, (self.shape, self.dtype, order, self.tobytes(order))

        if self.dtype.hasobject or self.flags.fnc:
            values = [
                self._storage[i]
                for i in offsets(self.shape, self._strides, self._offset)
            ]
            order = "F" if self.flags.fnc else "C"
            return _restore_array_values, (self.shape, self.dtype, order, values)
        return (
            array,
            (self.tolist(), self.dtype),
            {"_shape": self.shape, "_strides": self.copy()._strides},
        )

    def dumps(self, /):
        import pickle

        return pickle.dumps(self, protocol=2)

    def dump(self, /, file):
        from ._io import _file

        with _file(file, "wb") as stream:
            stream.write(self.dumps())

    def tofile(self, /, fid, sep="", format="%s"):
        from ._io import _file

        with _file(fid, "wb") as f:
            if not sep:
                if self.dtype.hasobject:
                    raise OSError("cannot write Python objects to a binary file")
                f.fileno()
            data = (
                sep.join(format % x for x in self.flat).encode()
                if sep
                else self.tobytes()
            )
            try:
                f.write(data)
            except TypeError:
                if not sep:
                    raise
                f.write(data.decode())
