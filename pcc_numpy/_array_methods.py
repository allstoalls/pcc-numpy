"""Device, buffer and file operations shared by array subclasses."""

import operator
import sys

from ._layout import normalize_shape, offsets
from ._dtype import dtype as descriptor
from ._storage import Buffer


class ArrayMethods:
    @property
    def device(self):
        return "cpu"

    def to_device(self, device, /, *, stream=None):
        if device != "cpu" or stream is not None:
            raise ValueError("only CPU without a stream is supported")
        return self

    @property
    def mT(self):
        if self.ndim < 2:
            raise ValueError("matrix transpose requires at least two dimensions")
        return self.swapaxes(-2, -1)

    @property
    def ctypes(self):
        from .ctypeslib import _ArrayCTypes

        return _ArrayCTypes(self)

    @property
    def data(self):
        if self.dtype.hasobject:
            raise TypeError("object storage has no raw buffer")
        start = self._offset * self._data.pitch + self._data.offset
        raw = memoryview(self._data.raw).cast("B")
        if self._data.readonly:
            raw = raw.toreadonly()
        if self._data.typed is not None and self.ndim == 1 and self._strides[0]:
            v = self._data.typed[self._offset :: self._strides[0]][: self.size]
            return v.toreadonly() if self._data.readonly else v
        if not self.flags.c_contiguous:
            raise BufferError(
                "Python memoryviews require a contiguous multidimensional buffer"
            )
        v = raw[start : start + self.nbytes]
        if self._data.typed is not None and self.size:
            return v.cast(self._data.typed.format, shape=self.shape)
        return v

    def getfield(self, dtype, offset=0):
        dt = descriptor(dtype)
        offset = operator.index(offset)
        if offset < 0 or dt.itemsize + offset > self.itemsize:
            raise ValueError("field exceeds itemsize")
        if dt.hasobject or self.dtype.hasobject:
            raise TypeError("cannot reinterpret object fields")
        return self._field(dt, offset)

    def setfield(self, val, dtype, offset=0):
        self.getfield(dtype, offset)[...] = val

    def setflags(self, write=None, align=None, uic=None):
        if uic:
            raise ValueError("cannot set writeback-if-copy")
        if align and not self.flags.aligned and getattr(self, "_aligned", True):
            raise ValueError("array is not aligned")
        if align is not None:
            self._aligned = bool(align)
        if write is not None:
            data = self._data
            if write and (
                (hasattr(self.base, "flags") and not self.base.flags.writeable)
                or not self.dtype.hasobject
                and memoryview(data.raw).readonly
            ):
                raise ValueError("cannot make storage writable")
            self._data = Buffer(
                self.dtype, 0, data.raw, data.offset, data.pitch, not write
            )

    def byteswap(self, inplace=False):
        a = self if inplace else self.copy("K")
        if a._data.readonly:
            raise ValueError("array is read-only")

        def swap(start, t):
            if t.fields:
                for part, off in t.fields.values():
                    swap(start + off, part)
            elif t.subdtype:
                for k in range(0, t.itemsize, t.base.itemsize):
                    swap(start + k, t.base)
            elif t.kind not in "bSOVT":
                width = 4 if t.kind == "U" else t.component.itemsize
                for i in range(start, start + t.itemsize, width):
                    buf = a._data.raw
                    buf[i : i + width] = bytes(buf[i : i + width])[::-1]

        for i in offsets(a.shape, a._strides, a._offset):
            swap(a._data.offset + i * a._data.pitch, a.dtype)
        return a

    def resize(self, *new_shape, refcheck=True):
        from ._array import empty

        if not new_shape or (len(new_shape) == 1 and new_shape[0] is None):
            return
        if len(new_shape) == 1:
            new_shape = new_shape[0]
        shape = normalize_shape(new_shape)
        if not self.flags.c_contiguous and not self.flags.f_contiguous:
            raise ValueError("resize requires a contiguous array")
        from ._layout import size_of

        if size_of(shape) != self.size and (
            self.base is not None or refcheck and sys.getrefcount(self) > 3
        ):
            raise ValueError("cannot resize an array with references")
        order = "F" if self.flags.f_contiguous and not self.flags.c_contiguous else "C"
        other = empty(shape, self.dtype, order)
        if other.size != self.size:
            for k in range(min(self.size, other.size)):
                other._data[k] = self._data[k]
            self._data = other._data
        self._shape, self._strides = other.shape, other._strides

    def __reduce__(self):
        from ._array import array

        return (
            array,
            (self.tolist(), self.dtype),
            {"_shape": self.shape, "_strides": self.copy()._strides},
        )

    def dumps(self):
        import pickle

        return pickle.dumps(self, protocol=2)

    def dump(self, file):
        from ._io import _file

        with _file(file, "wb") as stream:
            stream.write(self.dumps())

    def tofile(self, fid, sep="", format="%s"):
        from ._io import _file

        if not sep and self.dtype.hasobject:
            raise OSError("cannot write Python objects to a binary file")
        data = (
            sep.join(format % x for x in self.flat).encode() if sep else self.tobytes()
        )
        with _file(fid, "wb") as f:
            try:
                f.write(data)
            except TypeError:
                if not sep:
                    raise
                f.write(data.decode())
