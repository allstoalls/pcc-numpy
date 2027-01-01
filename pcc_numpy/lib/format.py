# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause


import io
import warnings

__all__ = [
    "ARRAY_ALIGN", "BUFFER_SIZE", "EXPECTED_KEYS", "GROWTH_AXIS_MAX_DIGITS",
    "MAGIC_LEN", "MAGIC_PREFIX", "descr_to_dtype", "drop_metadata",
    "dtype_to_descr", "header_data_from_array_1_0", "isfileobj", "magic",
    "open_memmap", "read_array", "read_array_header_1_0", "read_array_header_2_0",
    "read_magic", "write_array", "write_array_header_1_0", "write_array_header_2_0",
]

MAGIC_PREFIX = b"\x93NUMPY"
MAGIC_LEN = len(MAGIC_PREFIX) + 2
ARRAY_ALIGN = 64
GROWTH_AXIS_MAX_DIGITS = 21
_header_size_info = {
    (1, 0): ("<H", "latin1"),
    (2, 0): ("<I", "latin1"),
    (3, 0): ("<I", "utf8"),
}


# numpy/lib/_format_impl.py
def _check_version(version):
    if version not in [(1, 0), (2, 0), (3, 0), None]:
        msg = "we only support format version (1,0), (2,0), and (3,0), not %s"
        raise ValueError(msg % (version,))


def magic(major, minor):
    """Return the magic string for the given file format version."""
    if major < 0 or major > 255:
        raise ValueError("major version must be 0 <= major < 256")
    if minor < 0 or minor > 255:
        raise ValueError("minor version must be 0 <= minor < 256")
    return MAGIC_PREFIX + bytes([major, minor])


def read_magic(fp):
    """Read the magic string to get the version of the file format."""
    magic_str = _read_bytes(fp, MAGIC_LEN, "magic string")
    if magic_str[:-2] != MAGIC_PREFIX:
        msg = "the magic string is not correct; expected %r, got %r"
        raise ValueError(msg % (MAGIC_PREFIX, magic_str[:-2]))
    major, minor = magic_str[-2:]
    return major, minor


def _wrap_header(header, version):
    """Takes a stringified header, and attaches the prefix and padding to it"""
    import struct

    assert version is not None
    fmt, encoding = _header_size_info[version]
    header = header.encode(encoding)
    hlen = len(header) + 1
    padlen = ARRAY_ALIGN - ((MAGIC_LEN + struct.calcsize(fmt) + hlen) % ARRAY_ALIGN)
    try:
        header_prefix = magic(*version) + struct.pack(fmt, hlen + padlen)
    except struct.error:
        msg = f"Header length {hlen} too big for version={version}"
        raise ValueError(msg) from None

    # Pad the header with spaces and a final newline such that the magic
    # string, the header-length short and the header are aligned on a
    # ARRAY_ALIGN byte boundary.  This supports memory mapping of dtypes
    # aligned up to ARRAY_ALIGN on systems like Linux where mmap()
    # offset must be page-aligned (i.e. the beginning of the file).
    return header_prefix + header + b" " * padlen + b"\n"


def _wrap_header_guess_version(header):
    """Like `_wrap_header`, but chooses an appropriate version given the contents"""
    try:
        return _wrap_header(header, (1, 0))
    except ValueError:
        pass

    try:
        ret = _wrap_header(header, (2, 0))
    except UnicodeEncodeError:
        pass
    else:
        warnings.warn(
            "Stored array in format 2.0. It can only beread by NumPy >= 1.9",
            UserWarning,
            stacklevel=2,
        )
        return ret

    header = _wrap_header(header, (3, 0))
    warnings.warn(
        "Stored array in format 3.0. It can only be read by NumPy >= 1.17",
        UserWarning,
        stacklevel=2,
    )
    return header


def _write_array_header(fp, d, version=None):
    """Write the header for an array and returns the version used"""
    header = ["{"]
    for key, value in sorted(d.items()):
        # Need to use repr here, since we eval these when reading
        header.append(f"'{key}': {repr(value)}, ")
    header.append("}")
    header = "".join(header)

    # Add some spare space so that the array header can be modified in-place
    # when changing the array size, e.g. when growing it by appending data at
    # the end.
    shape = d["shape"]
    header += " " * (
        (GROWTH_AXIS_MAX_DIGITS - len(repr(shape[-1 if d["fortran_order"] else 0])))
        if len(shape) > 0
        else 0
    )

    if version is None:
        header = _wrap_header_guess_version(header)
    else:
        header = _wrap_header(header, version)
    fp.write(header)


def write_array_header_1_0(fp, d):
    """Write the header for an array using the 1.0 format."""
    _write_array_header(fp, d, (1, 0))


def write_array_header_2_0(fp, d):
    """Write the header for an array using the 2.0 format. The 2.0 format allows storing very large structured arrays."""
    _write_array_header(fp, d, (2, 0))


def _read_bytes(fp, size, error_template="ran out of data"):
    """Read from file-like object until size bytes are read."""
    data = b""
    while True:
        # io files (default in python3) return None or raise on
        # would-block, python2 file will truncate, probably nothing can be
        # done about that.  note that regular files can't be non-blocking
        try:
            r = fp.read(size - len(data))
            data += r
            if len(r) == 0 or len(data) == size:
                break
        except BlockingIOError:
            pass
    if len(data) != size:
        msg = "EOF: reading %s, expected %d bytes got %d"
        raise ValueError(msg % (error_template, size, len(data)))
    else:
        return data


def isfileobj(f):
    if not isinstance(f, (io.FileIO, io.BufferedReader, io.BufferedWriter)):
        return False
    try:
        # BufferedReader/Writer may raise OSError when
        # fetching `fileno()` (e.g. when wrapping BytesIO).
        f.fileno()
        return True
    except OSError:
        return False


BUFFER_SIZE = 262144
EXPECTED_KEYS = {"shape", "fortran_order", "descr"}
_MAX_HEADER_SIZE = 10000


from .._dtype import dtype as descriptor
from .._scalars import void


def dtype_to_descr(dtype):

    # NOTE: that drop_metadata may not return the right dtype e.g. for user
    #       dtypes.  In that case our code below would fail the same, though.
    new_dtype = drop_metadata(dtype)
    if new_dtype is not dtype:
        warnings.warn(
            "metadata on a dtype is not saved to an npy/npz. "
            "Use another format (such as pickle) to store it.",
            UserWarning,
            stacklevel=2,
        )
    dtype = new_dtype

    if dtype.names is not None:
        # This is a record array. The .descr is fine.  XXX: parts of the
        # record array with an empty name, like padding bytes, still get
        # fiddled with. This needs to be fixed in the C implementation of
        # dtype().
        return dtype.descr
    elif not type(dtype)._legacy:
        # this must be a user-defined dtype since numpy does not yet expose any
        # non-legacy dtypes in the public API
        #
        # non-legacy dtypes don't yet have __array_interface__
        # support. Instead, as a hack, we use pickle to save the array, and lie
        # that the dtype is object. When the array is loaded, the descriptor is
        # unpickled with the array and the object dtype in the header is
        # discarded.
        #
        # a future NEP should define a way to serialize user-defined
        # descriptors and ideally work out the possible security implications
        warnings.warn(
            "Custom dtypes are saved as python objects using the "
            "pickle protocol. Loading this file requires "
            "allow_pickle=True to be set.",
            UserWarning,
            stacklevel=2,
        )
        return "|O"
    else:
        return dtype.str


def descr_to_dtype(descr):

    if isinstance(descr, str):
        # No padding removal needed
        return descriptor(descr)
    elif isinstance(descr, tuple):
        # subtype, will always have a shape descr[1]
        dt = descr_to_dtype(descr[0])
        return descriptor((dt, descr[1]))

    titles = []
    names = []
    formats = []
    offsets = []
    offset = 0
    for field in descr:
        if len(field) == 2:
            name, descr_str = field
            dt = descr_to_dtype(descr_str)
        else:
            name, descr_str, shape = field
            dt = descriptor((descr_to_dtype(descr_str), shape))

        # Ignore padding bytes, which will be void bytes with '' as name
        # Once support for blank names is removed, only "if name == ''" needed)
        is_pad = name == "" and dt.type is void and dt.names is None
        if not is_pad:
            title, name = name if isinstance(name, tuple) else (None, name)
            titles.append(title)
            names.append(name)
            formats.append(dt)
            offsets.append(offset)
        offset += dt.itemsize

    return descriptor(
        {
            "names": names,
            "formats": formats,
            "titles": titles,
            "offsets": offsets,
            "itemsize": offset,
        }
    )


def drop_metadata(dtype, /):
    from .._dtype import dtype as descriptor

    if dtype.metadata is None:
        children = [dtype[key] for key in dtype.names or ()]
        if dtype.subdtype:
            children.append(dtype.base)
        if all(drop_metadata(t) is t for t in children):
            return dtype
    if dtype.fields:
        return descriptor(
            dict(
                names=dtype.names,
                formats=[drop_metadata(dtype[k]) for k in dtype.names],
                titles=[(dtype.fields[k][2:] or (None,))[0] for k in dtype.names],
                offsets=[dtype.fields[k][1] for k in dtype.names],
                itemsize=dtype.itemsize,
            )
        )
    if dtype.subdtype:
        return descriptor((drop_metadata(dtype.base), dtype.shape))
    return descriptor(dtype.str)


def _read_array_header(fp, version, max_header_size=_MAX_HEADER_SIZE):
    import ast
    from .._layout import normalize_shape

    _check_version(version)
    width = 2 if version == (1, 0) else 4
    n = int.from_bytes(_read_bytes(fp, width), "little")
    if n > max_header_size:
        raise ValueError("Header is too large for max_header_size")
    info = ast.literal_eval(
        _read_bytes(fp, n, "array header").decode(_header_size_info[version][1])
    )
    if not isinstance(info, dict) or set(info) != EXPECTED_KEYS:
        raise ValueError("invalid array header")
    if not isinstance(info["shape"], tuple) or not isinstance(
        info["fortran_order"], bool
    ):
        raise ValueError("invalid shape or layout")
    return (
        normalize_shape(info["shape"]),
        info["fortran_order"],
        descr_to_dtype(info["descr"]),
    )


def read_array(
    fp, allow_pickle=False, pickle_kwargs=None, *, max_header_size=_MAX_HEADER_SIZE
):
    from .._io import _read

    return _read(fp, allow_pickle, max_header_size, pickle_kwargs=pickle_kwargs)


def write_array(fp, array, version=None, allow_pickle=True, pickle_kwargs=None):
    from .._io import _write

    _check_version(version)
    _write(fp, array, allow_pickle, version, pickle_kwargs)


def open_memmap(
    filename,
    mode="r+",
    dtype=None,
    shape=None,
    fortran_order=False,
    version=None,
    *,
    max_header_size=_MAX_HEADER_SIZE,
):
    from .._io import _read, memmap
    from .._dtype import dtype as descriptor
    from .._layout import normalize_shape

    if hasattr(filename, "read"):
        raise ValueError("expected a path")
    if "w" not in mode:
        with open(filename, "rb") as f:
            return _read(f, False, max_header_size, mode, filename)
    _check_version(version)
    dt = descriptor(dtype)
    if dt.hasobject:
        raise ValueError("object arrays cannot be memory mapped")
    shape = normalize_shape(shape)
    with open(filename, "wb") as f:
        _write_array_header(
            f,
            dict(
                shape=shape, fortran_order=bool(fortran_order), descr=dtype_to_descr(dt)
            ),
            version,
        )
        start = f.tell()
    return memmap(filename, dt, "r+", start, shape, "F" if fortran_order else "C")


# numpy/lib/_format_impl.py
def header_data_from_array_1_0(array):
    """Get the dictionary of header metadata from a numpy.ndarray."""
    d = {"shape": array.shape}
    if array.flags.c_contiguous:
        d["fortran_order"] = False
    elif array.flags.f_contiguous:
        d["fortran_order"] = True
    else:
        d["fortran_order"] = False
    d["descr"] = dtype_to_descr(array.dtype)
    return d


def read_array_header_1_0(fp, max_header_size=_MAX_HEADER_SIZE):
    """Read an array header from a filelike object using the 1.0 file format"""
    return _read_array_header(fp, version=(1, 0), max_header_size=max_header_size)


def read_array_header_2_0(fp, max_header_size=_MAX_HEADER_SIZE):
    """Read an array header from a filelike object using the 2.0 file format"""
    return _read_array_header(fp, version=(2, 0), max_header_size=max_header_size)


def __dir__():
    return sorted(set(__all__) | {key for key in globals() if key.startswith("__")})
