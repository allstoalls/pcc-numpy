"""Python buffer views, memory maps and NPY / NPZ containers.

Adapted from NumPy 2.4.4, numpy/lib/_npyio_impl.py and numpy/_core/memmap.py.
Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
SPDX-License-Identifier: BSD-3-Clause. See licenses/NUMPY.txt.
"""

import io
import mmap
import operator
import os
import zipfile
from contextlib import nullcontext
from collections.abc import Mapping
from ._array import ndarray, asarray
from ._dtype import dtype as descriptor
from ._layout import c_strides, normalize_shape, size_of
from ._storage import Buffer
from .lib import format as fmt


def _external(a, raw, shape, dt, readonly, order="C", owner=None):
    a._shape = shape
    a._strides = c_strides(shape) if order == "C" else c_strides(shape[::-1])[::-1]
    a._offset = 0
    a._dtype = dt
    a._base = owner
    a._storage = Buffer(dt, 0, raw, readonly=readonly)
    return a


def _fixed(dtype):
    dt = descriptor(dtype)
    if dt.hasobject:
        raise ValueError("raw buffers cannot own object references")
    if not dt.itemsize:
        raise ValueError("dtype has no fixed width")
    return dt


def frombuffer(buffer, dtype=None, count=-1, offset=0, *, like=None):
    dt = descriptor(dtype)
    if dt.fields != {} or dt.itemsize or count < 0:
        dt = _fixed(dt)
    data = memoryview(buffer).cast("B")
    offset, count = operator.index(offset), operator.index(count)
    if not 0 <= offset <= len(data):
        raise ValueError("offset is outside the buffer")
    if count < 0:
        count, extra = divmod(len(data) - offset, dt.itemsize)
        if extra:
            raise ValueError("buffer size must be a multiple of element size")
    end = offset + count * dt.itemsize
    if end > len(data):
        raise ValueError("buffer too small for requested array")
    raw = data[offset:end]
    shape = (count,) + dt.shape
    return _external(
        object.__new__(ndarray), raw, shape, dt.base, data.readonly, owner=buffer
    )


def fromstring(string, dtype=float, count=-1, *, sep, like=None):
    if not sep:
        raise ValueError("binary input requires frombuffer")
    from ._text import _parse

    if isinstance(string, bytes):
        string = string.decode("ascii")
    dt = _fixed(dtype)
    values = string.split(None if sep.isspace() else sep)
    if values and not values[-1].strip():
        values.pop()
    if count >= 0:
        values = values[:count]
    if dt.kind == "c" and any(s.strip().lower().endswith(("+j", "-j")) for s in values):
        raise ValueError("complex input must specify the imaginary coefficient")
    return asarray([_parse(x.strip(), dt) for x in values], dt)


def _file(file, mode, ext=""):
    if hasattr(file, "read") or hasattr(file, "write"):
        return nullcontext(file)
    path = os.fspath(file)
    if isinstance(path, bytes):
        ext = ext.encode()
    if not path.endswith(ext):
        path += ext
    return open(path, mode)


def fromfile(file, dtype=None, count=-1, sep="", offset=0, *, like=None):
    dt = _fixed(dtype)
    with _file(file, "rb") as f:
        if sep:
            if offset:
                raise TypeError("offset only applies to binary data")
            return fromstring(f.read(), dt, count, sep=sep)
        if offset:
            f.seek(offset, 1)
        data = bytearray(f.read(-1 if count < 0 else dt.itemsize * count))
    return frombuffer(data, dt, len(data) // dt.itemsize)


class memmap(ndarray):
    """A file-backed array retaining its mapping across views."""

    def __init__(
        self, filename, dtype="u1", mode="r+", offset=0, shape=None, order="C"
    ):
        mode = {
            "readonly": "r",
            "copyonwrite": "c",
            "write": "r+",
            "writeable": "r+",
            "writable": "r+",
        }.get(mode, mode)
        if mode not in ("r", "r+", "w+", "c") or order not in ("C", "F"):
            raise ValueError("invalid memory map mode or order")
        if mode == "w+" and shape is None:
            raise ValueError("shape required when creating a file")
        dt = _fixed(dtype)
        offset = operator.index(offset)
        if offset < 0:
            raise ValueError("negative file offset")
        with _file(
            filename, {"r": "rb", "c": "rb", "r+": "r+b", "w+": "w+b"}[mode]
        ) as f:
            f.flush()
            length = os.fstat(f.fileno()).st_size
            if not length and mode in ("r", "c"):
                raise ValueError("cannot mmap an empty file")
            if shape is None:
                count, extra = divmod(length - offset, dt.itemsize)
                if extra:
                    raise ValueError("partial element at end of file")
                shape = (count,)
            shape = normalize_shape(shape)
            count = size_of(shape) * dt.itemsize
            end = offset + count
            if end > length and mode in ("r+", "w+"):
                f.truncate(end)
            elif end > length:
                raise ValueError("mapping extends past end of file")
            start = offset - offset % mmap.ALLOCATIONGRANULARITY
            access = {"r": mmap.ACCESS_READ, "c": mmap.ACCESS_COPY}.get(
                mode, mmap.ACCESS_WRITE
            )
            self._mmap = (
                mmap.mmap(f.fileno(), end - start, access=access, offset=start)
                if count
                else None
            )
            raw = (
                memoryview(self._mmap)[offset - start :]
                if count
                else memoryview(bytearray())
            )
            from pathlib import Path

            if isinstance(filename, Path):
                self.filename = filename.absolute()
            else:
                self.filename = (
                    os.path.abspath(f.name)
                    if isinstance(f.name, (str, bytes))
                    else None
                )
        self.mode = mode
        self.offset = offset
        _external(self, raw, shape + dt.shape, dt.base, mode == "r", order, self._mmap)

    def __array_finalize__(self, source):
        # Only views of the mapped storage retain the file handle.
        if isinstance(source, memmap) and self._storage.raw is source._storage.raw:
            self._mmap, self.filename = source._mmap, source.filename
            self.mode, self.offset = source.mode, source.offset
        else:
            self._mmap = self.filename = self.mode = self.offset = None

    def _view(self, shape, strides, offset, *, subok=True):
        if not subok:
            return super()._view(shape, strides, offset, subok=False)
        view = object.__new__(type(self))
        view.__dict__.update(self.__dict__)
        view._shape, view._strides, view._offset = shape, strides, offset
        view._base = self._base if isinstance(self._base, memmap) else self
        return view

    def __array_wrap__(self, obj, context=None, return_scalar=False, /):
        # A fresh allocation no longer owns a file mapping.
        if type(self) is memmap:
            return obj[()] if return_scalar and not obj.ndim else obj
        result = super().__array_wrap__(obj, context, return_scalar)
        if result._storage is not self._storage:
            result._mmap = result.filename = result.mode = result.offset = None
        return result

    def flush(self):
        if self._mmap is not None:
            self._mmap.flush()


def _pickle_text(value):
    return value.decode("ascii") if isinstance(value, bytes) else value


class _PickledDType:
    """Decode a descriptor stored in a legacy NumPy object pickle."""

    def __init__(self, spec, align=False, copy=False):
        self.value = descriptor(_pickle_text(spec), align=align)

    def __setstate__(self, state):
        version, byteorder, sub, names, fields, size, alignment, *rest = state
        if self.value.kind in "mM" and version == 4:
            self.value.__setstate__(state)
            return
        if names is not None:
            self.value = descriptor(
                dict(
                    names=[_pickle_text(k) for k in names],
                    formats=[fields[k][0].value for k in names],
                    offsets=[fields[k][1] for k in names],
                    itemsize=size,
                )
            )
        elif sub is not None:
            self.value = descriptor((sub[0].value, sub[1]))
        elif self.value.kind in "SUV" and size >= 0:
            self.value = descriptor(
                self.value.kind + str(size // (4 if self.value.kind == "U" else 1))
            )
        order = _pickle_text(byteorder)
        if order in ("<", ">"):
            self.value = self.value.newbyteorder(order)


class _PickledArray:
    def __setstate__(self, state):
        version, shape, dtype, fortran, data = state
        shape = normalize_shape(shape)
        dt = dtype.value
        order = "F" if fortran else "C"
        if isinstance(data, list):
            if len(data) != size_of(shape):
                raise ValueError("incorrect object count in array pickle")
            a = ndarray(shape, dt, order=order)
            for i, value in enumerate(data):
                a._storage[i] = dt.convert(value)
            self.value = a
        else:
            if dt.hasobject or len(data) != dt.itemsize * size_of(shape):
                raise ValueError("invalid raw data in array pickle")
            self.value = ndarray(shape, dt, buffer=bytearray(data), order=order)


def _reconstruct(subtype, shape, dtype):
    return _PickledArray()


def _load_pickle(file, **kwargs):
    """Only called after the caller explicitly opted into pickle loading."""
    import pickle

    class ArrayUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "numpy.random._pickle" and name == "__bit_generator_ctor":
                from .random import _restore_bit_generator

                return _restore_bit_generator
            if module == "numpy" and name == "ndarray":
                return ndarray
            if module == "numpy" and name == "dtype":
                return _PickledDType
            if (
                module
                in (
                    "numpy.core.multiarray",
                    "numpy._core.multiarray",
                    "numpy.core._internal",
                )
                and name == "_reconstruct"
            ):
                return _reconstruct
            if module == "numpy" or module.startswith("numpy."):
                raise pickle.UnpicklingError(
                    f"unsupported array pickle type {module}.{name}"
                )
            return super().find_class(module, name)

    result = ArrayUnpickler(file, **kwargs).load()
    if isinstance(result, (_PickledArray, _PickledDType)):
        return result.value
    return result


def _write(f, a, allow_pickle, version=None, pickle_kwargs=None):
    from ._construction import asanyarray

    a = asanyarray(a)
    header = fmt.header_data_from_array_1_0(a)
    fortran = header["fortran_order"]
    fmt._write_array_header(f, header, version)
    if a.dtype.hasobject or not type(a.dtype)._legacy:
        if not allow_pickle:
            raise ValueError("object arrays require allow_pickle")
        import pickle

        pickle.dump(a, f, protocol=4, **(pickle_kwargs or {}))
    elif not fortran and isinstance(f, (io.BufferedWriter, io.FileIO)):
        a.tofile(f)
    else:
        f.write(a.tobytes("F" if fortran else "C"))


def save(file, arr, allow_pickle=True):
    with _file(file, "wb", ".npy") as f:
        _write(f, arr, allow_pickle)


def _savez(file, args, kwds, compressed, allow_pickle):
    members = dict(kwds)
    for i, value in enumerate(args):
        name = f"arr_{i}"
        if name in members:
            raise ValueError(f"duplicate array name {name}")
        members[name] = value
    compression = zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED
    with (
        _file(file, "wb", ".npz") as f,
        zipfile.ZipFile(f, "w", compression=compression) as archive,
    ):
        for name, value in members.items():
            with archive.open(name + ".npy", "w", force_zip64=True) as fp:
                _write(fp, value, allow_pickle)


def savez(file, *args, allow_pickle=True, **kwds):
    _savez(file, args, kwds, False, allow_pickle)


def savez_compressed(file, *args, allow_pickle=True, **kwds):
    _savez(file, args, kwds, True, allow_pickle)


def _read(
    f, allow_pickle, max_header_size, mmap_mode=None, source=None, pickle_kwargs=None
):
    version = fmt.read_magic(f)
    shape, fortran, dt = fmt._read_array_header(
        f, version, 2**32 if allow_pickle else max_header_size
    )
    order = "F" if fortran else "C"
    if dt.hasobject:
        if not allow_pickle or mmap_mode is not None:
            raise ValueError(
                "object arrays require explicit pickle permission and cannot be memory mapped"
            )
        return _load_pickle(f, **(pickle_kwargs or {}))
    if mmap_mode is not None:
        if mmap_mode == "w+":
            raise ValueError("cannot truncate an array while loading it")
        return memmap(source, dt, mmap_mode, f.tell(), shape, order)
    length = size_of(shape) * dt.itemsize
    raw = bytearray()
    while len(raw) < length:
        block = f.read(min(1 << 20, length - len(raw)))
        if not block:
            raise ValueError(
                f"Failed to read all data for array. Expected {shape} = {size_of(shape)} elements, could only read {len(raw) // dt.itemsize} elements. (file seems not fully written?)"
            )
        raw.extend(block)
    return _external(object.__new__(ndarray), raw, shape, dt, False, order)


class NpzFile(Mapping):
    def __init__(
        self, file, allow_pickle=False, *, max_header_size=10000, pickle_kwargs=None
    ):
        self.pickle_kwargs = pickle_kwargs
        self.zip = zipfile.ZipFile(file, "r")
        self.files = [k[:-4] if k.endswith(".npy") else k for k in self.zip.namelist()]
        self.allow_pickle = allow_pickle
        self.max_header_size = max_header_size

    def __getitem__(self, key):
        name = key + ".npy" if key in self.files else key
        if name not in self.zip.namelist():
            name = key
        with self.zip.open(name) as f:
            if not name.endswith(".npy"):
                return f.read()
            return _read(
                f,
                self.allow_pickle,
                self.max_header_size,
                pickle_kwargs=self.pickle_kwargs,
            )

    def __len__(self):
        return len(self.files)

    def __iter__(self):
        return iter(self.files)

    def close(self):
        self.zip.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def load(
    file,
    mmap_mode=None,
    allow_pickle=False,
    fix_imports=True,
    encoding="ASCII",
    *,
    max_header_size=10000,
):
    with _file(file, "rb") as f:
        start = f.tell()
        magic = f.read(6)
        f.seek(start)
        if not magic:
            raise EOFError("no data left in file")
        kwargs = dict(fix_imports=fix_imports, encoding=encoding)
        if magic.startswith(b"PK"):
            return NpzFile(
                file,
                allow_pickle,
                max_header_size=max_header_size,
                pickle_kwargs=kwargs,
            )
        if magic == fmt.MAGIC_PREFIX:
            return _read(f, allow_pickle, max_header_size, mmap_mode, file, kwargs)
        if not allow_pickle:
            raise ValueError("unrecognized data, pickle loading disabled")
        return _load_pickle(f, **kwargs)
