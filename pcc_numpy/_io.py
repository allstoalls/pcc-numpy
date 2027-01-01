"""Python buffer views, memory maps and NPY / NPZ containers.

Adapted from NumPy 2.4.4, numpy/lib/_npyio_impl.py and numpy/_core/memmap.py.
Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
SPDX-License-Identifier: BSD-3-Clause. See licenses/NUMPY.txt.
"""

import contextlib
import io
import sys
import pickle
import weakref
import mmap
import operator
import os
from contextlib import nullcontext
from collections.abc import Mapping
from ._array import ndarray, asarray
from ._dtype import dtype as descriptor
from ._layout import c_strides, normalize_shape, size_of
from ._storage import Buffer
from .lib import format
from .lib.format import _MAX_HEADER_SIZE

np = sys.modules[__package__]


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
    view = memoryview(buffer)
    if view.suboffsets:
        raise BufferError("NumPy currently does not support buffers with suboffsets")
    data = view.cast("B")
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


def fromstring(string, dtype=float, count=-1, *, sep="", like=None):
    if not sep:
        raise ValueError("binary input requires frombuffer")
    from ._text import _parse

    if isinstance(string, bytes):
        string = string.decode("ascii")
    dt = _fixed(dtype)
    if dt.subdtype:
        raise ValueError("text input does not support subarray dtypes")
    values = string.split(None if sep.isspace() else sep)
    if values and not values[-1].strip():
        values.pop()
    if count >= 0:
        values = values[:count]
    if dt.kind == "c" and any(s.strip().lower().endswith(("+j", "-j")) for s in values):
        raise ValueError("complex input must specify the imaginary coefficient")
    if dt.kind in "bf":
        import re

        values = [re.sub(r"(?i)^([+-]?nan)\([A-Za-z0-9_]*\)$", r"\1", v.strip()) for v in values]
        if dt.kind == "b":
            return asarray([bool(float(v)) for v in values], dt)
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


@contextlib.contextmanager
def _binary_reader(file):
    if not hasattr(file, "read"):
        with open(file, "rb") as reader:
            yield reader
        return
    file.flush()
    position = file.tell()
    original_fd = file.fileno()
    physical = os.lseek(original_fd, 0, os.SEEK_CUR)
    fd = operator.index(os.dup(original_fd))
    if not 0 <= fd <= 2**31 - 1:
        raise OSError("invalid duplicated file descriptor")
    try:
        with open(fd, "rb", closefd=False) as reader:
            reader.seek(position)
            try:
                yield reader
            finally:
                position = reader.tell()
    finally:
        os.close(fd)
        # A buffered reader may have read ahead of its logical position.
        os.lseek(original_fd, physical, os.SEEK_SET)
        file.seek(position)


def fromfile(file, dtype=None, count=-1, sep="", offset=0, *, like=None):
    if descriptor(dtype).hasobject:
        raise ValueError("Cannot read into object array")
    dt = _fixed(dtype)
    with _binary_reader(file) as f:
        if sep:
            if offset:
                raise TypeError("'offset' argument only permitted for binary files")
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
        if len(state) == 5:
            state = (0, *state)
        if len(state) == 6:
            version, byteorder, sub, fields, size, alignment = state
            names = fields.pop(-1) if fields is not None else None
            state = (version, byteorder, sub, names, fields, size, alignment)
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
        if len(state) == 4:
            state = (0, *state)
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
            if isinstance(data, str):
                data = data.encode("latin1")
            self.value = ndarray(shape, dt, buffer=bytearray(data), order=order)


def _reconstruct(subtype, shape, dtype):
    return _PickledArray()


def _ufunc_reconstruct(module, name):
    from . import _ops
    from ._ufunc import ufunc

    if module in ("numpy", "numpy.core.umath", "numpy._core.umath", "numpy.core._multiarray_umath", "numpy._core._multiarray_umath"):
        operation = getattr(_ops, name, None)
        if isinstance(operation, ufunc):
            return operation
    raise pickle.UnpicklingError(f"unsupported ufunc {module}.{name}")


def _legacy_scalar(dt, data):
    from ._core.multiarray import scalar

    if isinstance(data, str):
        data = data.encode("latin1")
    return scalar(dt.value, data)


def _legacy_buffer(buf, dt, shape, order, axis_order=None):
    from ._core.numeric import _frombuffer

    return _frombuffer(buf, dt.value, shape, order, axis_order)


def _load_pickle(file, **kwargs):
    """Only called after the caller explicitly opted into pickle loading."""
    import pickle

    class ArrayUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module in ("numpy.core", "numpy._core") and name == "_ufunc_reconstruct":
                return _ufunc_reconstruct
            if module == "numpy.random._pickle" and name == "__generator_ctor":
                from .random import _restore_generator

                return _restore_generator
            if module == "numpy.random._pickle" and name == "__bit_generator_ctor":
                from .random import _restore_bit_generator

                return _restore_bit_generator
            if (
                module in ("numpy.core.multiarray", "numpy._core.multiarray")
                and name == "scalar"
            ):
                return _legacy_scalar
            if (
                module in ("numpy.core.numeric", "numpy._core.numeric")
                and name == "_frombuffer"
            ):
                return _legacy_buffer
            if module in (
                "numpy.core._multiarray_umath",
                "numpy._core._multiarray_umath",
            ):
                from . import _ops
                from ._ufunc import ufunc

                operation = getattr(_ops, name, None)
                if isinstance(operation, ufunc):
                    return operation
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
    header = format.header_data_from_array_1_0(a)
    fortran = header["fortran_order"]
    format._write_array_header(f, header, version)
    if a.dtype.hasobject or not type(a.dtype)._legacy:
        if not allow_pickle:
            raise ValueError("Object arrays cannot be saved when allow_pickle=False")
        pickle.dump(a, f, protocol=4, **(pickle_kwargs or {}))
    elif (
        isinstance(f, (io.BufferedWriter, io.FileIO))
        and type(a).tofile is not ndarray.tofile
    ):
        # Preserve subclass file semantics before taking the raw storage path.
        (a.T if fortran else a).tofile(f)
    elif (
        a.flags.forc
        and a._storage.pitch == a.itemsize
        and not isinstance(a._storage.raw, list)
    ):
        # Contiguous C and Fortran arrays are already in file order. Avoid
        # building a second array-sized bytes object when streaming to ZIP.
        start = a._storage.offset + a._offset * a.itemsize
        stop = start + a.nbytes
        chunk = 1 << 20
        with memoryview(a._storage.raw).cast("B") as view:
            for offset in range(start, stop, chunk):
                f.write(view[offset : min(offset + chunk, stop)])
    else:
        f.write(asarray(a).tobytes("F" if fortran else "C"))


def save(file, arr, allow_pickle=True):
    """
    Save an array to a binary file in NumPy ``.npy`` format.

    Parameters
    ----------
    file : file, str, or pathlib.Path
        File or filename to which the data is saved. If file is a file-object,
        then the filename is unchanged.  If file is a string or Path,
        a ``.npy`` extension will be appended to the filename if it does not
        already have one.
    arr : array_like
        Array data to be saved.
    allow_pickle : bool, optional
        Allow saving object arrays using Python pickles. Reasons for
        disallowing pickles include security (loading pickled data can execute
        arbitrary code) and portability (pickled objects may not be loadable
        on different Python installations, for example if the stored objects
        require libraries that are not available, and not all pickled data is
        compatible between different versions of Python).
        Default: True

    See Also
    --------
    savez : Save several arrays into a ``.npz`` archive
    savetxt, load

    Notes
    -----
    For a description of the ``.npy`` format, see :py:mod:`numpy.lib.format`.

    Any data saved to the file is appended to the end of the file.

    Examples
    --------
    >>> import numpy as np

    >>> from tempfile import TemporaryFile
    >>> outfile = TemporaryFile()

    >>> x = np.arange(10)
    >>> np.save(outfile, x)

    >>> _ = outfile.seek(0) # Only needed to simulate closing & reopening file
    >>> np.load(outfile)
    array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])


    >>> with open('test.npy', 'wb') as f:
    ...     np.save(f, np.array([1, 2]))
    ...     np.save(f, np.array([1, 3]))
    >>> with open('test.npy', 'rb') as f:
    ...     a = np.load(f)
    ...     b = np.load(f)
    >>> print(a, b)
    # [1 2] [1 3]
    """
    if hasattr(file, 'write'):
        file_ctx = contextlib.nullcontext(file)
    else:
        file = os.fspath(file)
        if not file.endswith('.npy'):
            file = file + '.npy'
        file_ctx = open(file, "wb")

    with file_ctx as fid:
        arr = np.asanyarray(arr)
        format.write_array(fid, arr, allow_pickle=allow_pickle)


def savez(file, *args, allow_pickle=True, **kwds):
    """Save several arrays into a single file in uncompressed ``.npz`` format.

    Provide arrays as keyword arguments to store them under the
    corresponding name in the output file: ``savez(fn, x=x, y=y)``.

    If arrays are specified as positional arguments, i.e., ``savez(fn,
    x, y)``, their names will be `arr_0`, `arr_1`, etc.

    Parameters
    ----------
    file : file, str, or pathlib.Path
        Either the filename (string) or an open file (file-like object)
        where the data will be saved. If file is a string or a Path, the
        ``.npz`` extension will be appended to the filename if it is not
        already there.
    args : Arguments, optional
        Arrays to save to the file. Please use keyword arguments (see
        `kwds` below) to assign names to arrays.  Arrays specified as
        args will be named "arr_0", "arr_1", and so on.
    allow_pickle : bool, optional
        Allow saving object arrays using Python pickles. Reasons for
        disallowing pickles include security (loading pickled data can execute
        arbitrary code) and portability (pickled objects may not be loadable
        on different Python installations, for example if the stored objects
        require libraries that are not available, and not all pickled data is
        compatible between different versions of Python).
        Default: True
    kwds : Keyword arguments, optional
        Arrays to save to the file. Each array will be saved to the
        output file with its corresponding keyword name.

    Returns
    -------
    None

    See Also
    --------
    save : Save a single array to a binary file in NumPy format.
    savetxt : Save an array to a file as plain text.
    savez_compressed : Save several arrays into a compressed ``.npz`` archive

    Notes
    -----
    The ``.npz`` file format is a zipped archive of files named after the
    variables they contain.  The archive is not compressed and each file
    in the archive contains one variable in ``.npy`` format. For a
    description of the ``.npy`` format, see :py:mod:`numpy.lib.format`.

    When opening the saved ``.npz`` file with `load` a `~lib.npyio.NpzFile`
    object is returned. This is a dictionary-like object which can be queried
    for its list of arrays (with the ``.files`` attribute), and for the arrays
    themselves.

    Keys passed in `kwds` are used as filenames inside the ZIP archive.
    Therefore, keys should be valid filenames; e.g., avoid keys that begin with
    ``/`` or contain ``.``.

    When naming variables with keyword arguments, it is not possible to name a
    variable ``file``, as this would cause the ``file`` argument to be defined
    twice in the call to ``savez``.

    Examples
    --------
    >>> import numpy as np
    >>> from tempfile import TemporaryFile
    >>> outfile = TemporaryFile()
    >>> x = np.arange(10)
    >>> y = np.sin(x)

    Using `savez` with \\*args, the arrays are saved with default names.

    >>> np.savez(outfile, x, y)
    >>> _ = outfile.seek(0) # Only needed to simulate closing & reopening file
    >>> npzfile = np.load(outfile)
    >>> npzfile.files
    ['arr_0', 'arr_1']
    >>> npzfile['arr_0']
    array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])

    Using `savez` with \\**kwds, the arrays are saved with the keyword names.

    >>> outfile = TemporaryFile()
    >>> np.savez(outfile, x=x, y=y)
    >>> _ = outfile.seek(0)
    >>> npzfile = np.load(outfile)
    >>> sorted(npzfile.files)
    ['x', 'y']
    >>> npzfile['x']
    array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])

    """
    _savez(file, args, kwds, False, allow_pickle=allow_pickle)


def savez_compressed(file, *args, allow_pickle=True, **kwds):
    """
    Save several arrays into a single file in compressed ``.npz`` format.

    Provide arrays as keyword arguments to store them under the
    corresponding name in the output file: ``savez_compressed(fn, x=x, y=y)``.

    If arrays are specified as positional arguments, i.e.,
    ``savez_compressed(fn, x, y)``, their names will be `arr_0`, `arr_1`, etc.

    Parameters
    ----------
    file : file, str, or pathlib.Path
        Either the filename (string) or an open file (file-like object)
        where the data will be saved. If file is a string or a Path, the
        ``.npz`` extension will be appended to the filename if it is not
        already there.
    args : Arguments, optional
        Arrays to save to the file. Please use keyword arguments (see
        `kwds` below) to assign names to arrays.  Arrays specified as
        args will be named "arr_0", "arr_1", and so on.
    allow_pickle : bool, optional
        Allow saving object arrays using Python pickles. Reasons for
        disallowing pickles include security (loading pickled data can execute
        arbitrary code) and portability (pickled objects may not be loadable
        on different Python installations, for example if the stored objects
        require libraries that are not available, and not all pickled data is
        compatible between different versions of Python).
        Default: True
    kwds : Keyword arguments, optional
        Arrays to save to the file. Each array will be saved to the
        output file with its corresponding keyword name.

    Returns
    -------
    None

    See Also
    --------
    numpy.save : Save a single array to a binary file in NumPy format.
    numpy.savetxt : Save an array to a file as plain text.
    numpy.savez : Save several arrays into an uncompressed ``.npz`` file format
    numpy.load : Load the files created by savez_compressed.

    Notes
    -----
    The ``.npz`` file format is a zipped archive of files named after the
    variables they contain.  The archive is compressed with
    ``zipfile.ZIP_DEFLATED`` and each file in the archive contains one variable
    in ``.npy`` format. For a description of the ``.npy`` format, see
    :py:mod:`numpy.lib.format`.


    When opening the saved ``.npz`` file with `load` a `~lib.npyio.NpzFile`
    object is returned. This is a dictionary-like object which can be queried
    for its list of arrays (with the ``.files`` attribute), and for the arrays
    themselves.

    Examples
    --------
    >>> import numpy as np
    >>> test_array = np.random.rand(3, 2)
    >>> test_vector = np.random.rand(4)
    >>> np.savez_compressed('/tmp/123', a=test_array, b=test_vector)
    >>> loaded = np.load('/tmp/123.npz')
    >>> print(np.array_equal(test_array, loaded['a']))
    True
    >>> print(np.array_equal(test_vector, loaded['b']))
    True

    """
    _savez(file, args, kwds, True, allow_pickle=allow_pickle)


def _savez(file, args, kwds, compress, allow_pickle=True, pickle_kwargs=None):
    # Import is postponed to here since zipfile depends on gzip, an optional
    # component of the so-called standard library.
    import zipfile

    if not hasattr(file, 'write'):
        file = os.fspath(file)
        if not file.endswith('.npz'):
            file = file + '.npz'

    namedict = kwds
    for i, val in enumerate(args):
        key = 'arr_%d' % i
        if key in namedict.keys():
            raise ValueError(
                f"Cannot use un-named variables and keyword {key}")
        namedict[key] = val

    if compress:
        compression = zipfile.ZIP_DEFLATED
    else:
        compression = zipfile.ZIP_STORED

    zipf = zipfile_factory(file, mode="w", compression=compression)
    try:
        for key, val in namedict.items():
            fname = key + '.npy'
            val = np.asanyarray(val)
            # always force zip64, gh-10776
            with zipf.open(fname, 'w', force_zip64=True) as fid:
                format.write_array(fid, val,
                                   allow_pickle=allow_pickle,
                                   pickle_kwargs=pickle_kwargs)
    finally:
        zipf.close()


def _read(
    f, allow_pickle, max_header_size, mmap_mode=None, source=None, pickle_kwargs=None
):
    version = format.read_magic(f)
    shape, fortran, dt = format._read_array_header(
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


class BagObj:
    """
    BagObj(obj)

    Convert attribute look-ups to getitems on the object passed in.

    Parameters
    ----------
    obj : class instance
        Object on which attribute look-up is performed.

    Examples
    --------
    >>> import numpy as np
    >>> from numpy.lib._npyio_impl import BagObj as BO
    >>> class BagDemo:
    ...     def __getitem__(self, key): # An instance of BagObj(BagDemo)
    ...                                 # will call this method when any
    ...                                 # attribute look-up is required
    ...         result = "Doesn't matter what you want, "
    ...         return result + "you're gonna get this"
    ...
    >>> demo_obj = BagDemo()
    >>> bagobj = BO(demo_obj)
    >>> bagobj.hello_there
    "Doesn't matter what you want, you're gonna get this"
    >>> bagobj.I_can_be_anything
    "Doesn't matter what you want, you're gonna get this"

    """

    def __init__(self, obj):
        # Use weakref to make NpzFile objects collectable by refcount
        self._obj = weakref.proxy(obj)

    def __getattribute__(self, key):
        try:
            return object.__getattribute__(self, '_obj')[key]
        except KeyError:
            raise AttributeError(key) from None

    def __dir__(self):
        """
        Enables dir(bagobj) to list the files in an NpzFile.

        This also enables tab-completion in an interpreter or IPython.
        """
        return list(object.__getattribute__(self, '_obj').keys())


def zipfile_factory(file, *args, **kwargs):
    """
    Create a ZipFile.

    Allows for Zip64, and the `file` argument can accept file, str, or
    pathlib.Path objects. `args` and `kwargs` are passed to the zipfile.ZipFile
    constructor.
    """
    if not hasattr(file, 'read'):
        file = os.fspath(file)
    import zipfile
    kwargs['allowZip64'] = True
    return zipfile.ZipFile(file, *args, **kwargs)


class NpzFile(Mapping):
    """
    NpzFile(fid)

    A dictionary-like object with lazy-loading of files in the zipped
    archive provided on construction.

    `NpzFile` is used to load files in the NumPy ``.npz`` data archive
    format. It assumes that files in the archive have a ``.npy`` extension,
    other files are ignored.

    The arrays and file strings are lazily loaded on either
    getitem access using ``obj['key']`` or attribute lookup using
    ``obj.f.key``. A list of all files (without ``.npy`` extensions) can
    be obtained with ``obj.files`` and the ZipFile object itself using
    ``obj.zip``.

    Attributes
    ----------
    files : list of str
        List of all files in the archive with a ``.npy`` extension.
    zip : ZipFile instance
        The ZipFile object initialized with the zipped archive.
    f : BagObj instance
        An object on which attribute can be performed as an alternative
        to getitem access on the `NpzFile` instance itself.
    allow_pickle : bool, optional
        Allow loading pickled data. Default: False
    pickle_kwargs : dict, optional
        Additional keyword arguments to pass on to pickle.load.
        These are only useful when loading object arrays saved on
        Python 2.
    max_header_size : int, optional
        Maximum allowed size of the header.  Large headers may not be safe
        to load securely and thus require explicitly passing a larger value.
        See :py:func:`ast.literal_eval()` for details.
        This option is ignored when `allow_pickle` is passed.  In that case
        the file is by definition trusted and the limit is unnecessary.

    Parameters
    ----------
    fid : file, str, or pathlib.Path
        The zipped archive to open. This is either a file-like object
        or a string containing the path to the archive.
    own_fid : bool, optional
        Whether NpzFile should close the file handle.
        Requires that `fid` is a file-like object.

    Examples
    --------
    >>> import numpy as np
    >>> from tempfile import TemporaryFile
    >>> outfile = TemporaryFile()
    >>> x = np.arange(10)
    >>> y = np.sin(x)
    >>> np.savez(outfile, x=x, y=y)
    >>> _ = outfile.seek(0)

    >>> npz = np.load(outfile)
    >>> isinstance(npz, np.lib.npyio.NpzFile)
    True
    >>> npz
    NpzFile 'object' with keys: x, y
    >>> sorted(npz.files)
    ['x', 'y']
    >>> npz['x']  # getitem access
    array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    >>> npz.f.x  # attribute lookup
    array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])

    """
    # Make __exit__ safe if zipfile_factory raises an exception
    zip = None
    fid = None
    _MAX_REPR_ARRAY_COUNT = 5

    def __init__(self, fid, own_fid=False, allow_pickle=False,
                 pickle_kwargs=None, *,
                 max_header_size=_MAX_HEADER_SIZE):
        # Import is postponed to here since zipfile depends on gzip, an
        # optional component of the so-called standard library.
        _zip = zipfile_factory(fid)
        _files = _zip.namelist()
        self.files = [name.removesuffix(".npy") for name in _files]
        self._files = dict(zip(self.files, _files))
        self._files.update(zip(_files, _files))
        self.allow_pickle = allow_pickle
        self.max_header_size = max_header_size
        self.pickle_kwargs = pickle_kwargs
        self.zip = _zip
        self.f = BagObj(self)
        if own_fid:
            self.fid = fid

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):
        """
        Close the file.

        """
        if self.zip is not None:
            self.zip.close()
            self.zip = None
        if self.fid is not None:
            self.fid.close()
            self.fid = None
        self.f = None  # break reference cycle

    def __del__(self):
        self.close()

    # Implement the Mapping ABC
    def __iter__(self):
        return iter(self.files)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, key):
        try:
            key = self._files[key]
        except KeyError:
            raise KeyError(f"{key} is not a file in the archive") from None
        else:
            with self.zip.open(key) as bytes:
                magic = bytes.read(len(format.MAGIC_PREFIX))
                bytes.seek(0)
                if magic == format.MAGIC_PREFIX:
                    # FIXME: This seems like it will copy strings around
                    #   more than is strictly necessary.  The zipfile
                    #   will read the string and then
                    #   the format.read_array will copy the string
                    #   to another place in memory.
                    #   It would be better if the zipfile could read
                    #   (or at least uncompress) the data
                    #   directly into the array memory.
                    return format.read_array(
                        bytes,
                        allow_pickle=self.allow_pickle,
                        pickle_kwargs=self.pickle_kwargs,
                        max_header_size=self.max_header_size
                    )
                else:
                    return bytes.read()

    def __contains__(self, key):
        return (key in self._files)

    def __repr__(self):
        # Get filename or default to `object`
        if isinstance(self.fid, str):
            filename = self.fid
        else:
            filename = getattr(self.fid, "name", "object")

        # Get the name of arrays
        array_names = ', '.join(self.files[:self._MAX_REPR_ARRAY_COUNT])
        if len(self.files) > self._MAX_REPR_ARRAY_COUNT:
            array_names += "..."
        return f"NpzFile {filename!r} with keys: {array_names}"

    # Work around problems with the docstrings in the Mapping methods
    # They contain a `->`, which confuses the type annotation interpretations
    # of sphinx-docs. See gh-25964

    def get(self, key, default=None, /):
        """
        D.get(k,[,d]) returns D[k] if k in D, else d.  d defaults to None.
        """
        return Mapping.get(self, key, default)

    def items(self):
        """
        D.items() returns a set-like object providing a view on the items
        """
        return Mapping.items(self)

    def keys(self):
        """
        D.keys() returns a set-like object providing a view on the keys
        """
        return Mapping.keys(self)

    def values(self):
        """
        D.values() returns a set-like object providing a view on the values
        """
        return Mapping.values(self)


def load(file, mmap_mode=None, allow_pickle=False, fix_imports=True,
         encoding='ASCII', *, max_header_size=_MAX_HEADER_SIZE):
    """
    Load arrays or pickled objects from ``.npy``, ``.npz`` or pickled files.

    .. warning:: Loading files that contain object arrays uses the ``pickle``
                 module, which is not secure against erroneous or maliciously
                 constructed data. Consider passing ``allow_pickle=False`` to
                 load data that is known not to contain object arrays for the
                 safer handling of untrusted sources.

    Parameters
    ----------
    file : file-like object, string, or pathlib.Path
        The file to read. File-like objects must support the
        ``seek()`` and ``read()`` methods and must always
        be opened in binary mode.  Pickled files require that the
        file-like object support the ``readline()`` method as well.
    mmap_mode : {None, 'r+', 'r', 'w+', 'c'}, optional
        If not None, then memory-map the file, using the given mode (see
        `numpy.memmap` for a detailed description of the modes).  A
        memory-mapped array is kept on disk. However, it can be accessed
        and sliced like any ndarray.  Memory mapping is especially useful
        for accessing small fragments of large files without reading the
        entire file into memory.
    allow_pickle : bool, optional
        Allow loading pickled object arrays stored in npy files. Reasons for
        disallowing pickles include security, as loading pickled data can
        execute arbitrary code. If pickles are disallowed, loading object
        arrays will fail. Default: False
    fix_imports : bool, optional
        Only useful when loading Python 2 generated pickled files,
        which includes npy/npz files containing object arrays. If `fix_imports`
        is True, pickle will try to map the old Python 2 names to the new names
        used in Python 3.
    encoding : str, optional
        What encoding to use when reading Python 2 strings. Only useful when
        loading Python 2 generated pickled files, which includes
        npy/npz files containing object arrays. Values other than 'latin1',
        'ASCII', and 'bytes' are not allowed, as they can corrupt numerical
        data. Default: 'ASCII'
    max_header_size : int, optional
        Maximum allowed size of the header.  Large headers may not be safe
        to load securely and thus require explicitly passing a larger value.
        See :py:func:`ast.literal_eval()` for details.
        This option is ignored when `allow_pickle` is passed.  In that case
        the file is by definition trusted and the limit is unnecessary.

    Returns
    -------
    result : array, tuple, dict, etc.
        Data stored in the file. For ``.npz`` files, the returned instance
        of NpzFile class must be closed to avoid leaking file descriptors.

    Raises
    ------
    OSError
        If the input file does not exist or cannot be read.
    UnpicklingError
        If ``allow_pickle=True``, but the file cannot be loaded as a pickle.
    ValueError
        The file contains an object array, but ``allow_pickle=False`` given.
    EOFError
        When calling ``np.load`` multiple times on the same file handle,
        if all data has already been read

    See Also
    --------
    save, savez, savez_compressed, loadtxt
    memmap : Create a memory-map to an array stored in a file on disk.
    lib.format.open_memmap : Create or load a memory-mapped ``.npy`` file.

    Notes
    -----
    - If the file contains pickle data, then whatever object is stored
      in the pickle is returned.
    - If the file is a ``.npy`` file, then a single array is returned.
    - If the file is a ``.npz`` file, then a dictionary-like object is
      returned, containing ``{filename: array}`` key-value pairs, one for
      each file in the archive.
    - If the file is a ``.npz`` file, the returned value supports the
      context manager protocol in a similar fashion to the open function::

        with load('foo.npz') as data:
            a = data['a']

      The underlying file descriptor is closed when exiting the 'with'
      block.

    Examples
    --------
    >>> import numpy as np

    Store data to disk, and load it again:

    >>> np.save('/tmp/123', np.array([[1, 2, 3], [4, 5, 6]]))
    >>> np.load('/tmp/123.npy')
    array([[1, 2, 3],
           [4, 5, 6]])

    Store compressed data to disk, and load it again:

    >>> a=np.array([[1, 2, 3], [4, 5, 6]])
    >>> b=np.array([1, 2])
    >>> np.savez('/tmp/123.npz', a=a, b=b)
    >>> data = np.load('/tmp/123.npz')
    >>> data['a']
    array([[1, 2, 3],
           [4, 5, 6]])
    >>> data['b']
    array([1, 2])
    >>> data.close()

    Mem-map the stored array, and then access the second row
    directly from disk:

    >>> X = np.load('/tmp/123.npy', mmap_mode='r')
    >>> X[1, :]
    memmap([4, 5, 6])

    """
    if encoding not in ('ASCII', 'latin1', 'bytes'):
        # The 'encoding' value for pickle also affects what encoding
        # the serialized binary data of NumPy arrays is loaded
        # in. Pickle does not pass on the encoding information to
        # NumPy. The unpickling code in numpy._core.multiarray is
        # written to assume that unicode data appearing where binary
        # should be is in 'latin1'. 'bytes' is also safe, as is 'ASCII'.
        #
        # Other encoding values can corrupt binary data, and we
        # purposefully disallow them. For the same reason, the errors=
        # argument is not exposed, as values other than 'strict'
        # result can similarly silently corrupt numerical data.
        raise ValueError("encoding must be 'ASCII', 'latin1', or 'bytes'")

    pickle_kwargs = {'encoding': encoding, 'fix_imports': fix_imports}

    with contextlib.ExitStack() as stack:
        if hasattr(file, 'read'):
            fid = file
            own_fid = False
        else:
            fid = stack.enter_context(open(os.fspath(file), "rb"))
            own_fid = True

        # Code to distinguish from NumPy binary files and pickles.
        _ZIP_PREFIX = b'PK\x03\x04'
        _ZIP_SUFFIX = b'PK\x05\x06'  # empty zip files start with this
        N = len(format.MAGIC_PREFIX)
        magic = fid.read(N)
        if not magic:
            raise EOFError("No data left in file")
        # If the file size is less than N, we need to make sure not
        # to seek past the beginning of the file
        fid.seek(-min(N, len(magic)), 1)  # back-up
        if magic.startswith((_ZIP_PREFIX, _ZIP_SUFFIX)):
            # zip-file (assume .npz)
            # Potentially transfer file ownership to NpzFile
            ret = NpzFile(fid, own_fid=own_fid, allow_pickle=allow_pickle,
                          pickle_kwargs=pickle_kwargs,
                          max_header_size=max_header_size)
            stack.pop_all()
            return ret
        elif magic == format.MAGIC_PREFIX:
            # .npy file
            if mmap_mode:
                # Loading must not truncate an existing file. Creation belongs
                # to open_memmap with an explicit shape and dtype.
                if mmap_mode == "w+":
                    raise ValueError("cannot truncate an array while loading it")
                if allow_pickle:
                    max_header_size = 2**64
                return format.open_memmap(file, mode=mmap_mode,
                                          max_header_size=max_header_size)
            else:
                return format.read_array(fid, allow_pickle=allow_pickle,
                                         pickle_kwargs=pickle_kwargs,
                                         max_header_size=max_header_size)
        else:
            # Try a pickle
            if not allow_pickle:
                raise ValueError(
                    "This file contains pickled (object) data. If you trust "
                    "the file you can load it unsafely using the "
                    "`allow_pickle=` keyword argument or `pickle.load()`.")
            try:
                return _load_pickle(fid, **pickle_kwargs)
            except Exception as e:
                raise pickle.UnpicklingError(
                    f"Failed to interpret file {file!r} as a pickle") from e
