# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause


from collections import Counter


# numpy/_core/records.py
def find_duplicate(list):
    """Find duplication in a list, return a list of duplicated elements"""
    return [item for item, counts in Counter(list).items() if counts > 1]


import sys
import re
from .._classes import record, recarray
from .._dtype import dtype as descriptor
from .._layout import size_of

np = sys.modules[__package__.rpartition(".")[0]]

__all__ = [
    "array",
    "find_duplicate",
    "format_parser",
    "fromarrays",
    "fromfile",
    "fromrecords",
    "fromstring",
    "recarray",
    "record",
]


class format_parser:
    def __init__(self, formats, names, titles, aligned=False, byteorder=None):
        if isinstance(formats, str):
            formats = re.split(r",\s*(?![^()]*\))", formats)
        if isinstance(names, str):
            names = [n.strip() for n in names.split(",")]
        if isinstance(formats, descriptor):
            names = names or formats.names
            formats = (
                [formats[k] for k in formats.names] if formats.names else [formats]
            )
        self.names = list(names or [])[: len(formats)]
        self.names.extend("f" + str(k) for k in range(len(self.names), len(formats)))
        self.formats = list(formats)
        self.titles = list(titles or []) + [None] * max(
            0, len(formats) - len(titles or [])
        )
        self.dtype = descriptor(list(zip(self.names, self.formats)), align=aligned)
        if byteorder:
            self.dtype = self.dtype.newbyteorder(byteorder)


def _spec(dtype, formats, names, titles, aligned, byteorder):
    if dtype is not None and not (isinstance(dtype, str) and "," in dtype):
        dt = descriptor(dtype)
        if names is None:
            return dt.newbyteorder(byteorder) if byteorder else dt
        formats = dt
    elif dtype is not None:
        formats = dtype
    if formats is None:
        raise ValueError("a dtype or formats must be specified")
    return format_parser(formats, names, titles, aligned, byteorder).dtype


def fromarrays(
    arrayList,
    dtype=None,
    shape=None,
    formats=None,
    names=None,
    titles=None,
    aligned=False,
    byteorder=None,
):
    cols = [np.asarray(col) for col in arrayList]
    if formats is None and dtype is None:
        formats = [c.dtype for c in cols]
    dt = _spec(dtype, formats, names, titles, aligned, byteorder)
    if len(cols) != len(dt.names):
        raise ValueError("number of arrays and fields must match")
    if shape is None:
        shape = cols[0].shape[: cols[0].ndim - len(dt[0].shape)]
    result = recarray(shape, dtype=dt)
    for name, col in zip(dt.names, cols):
        if result[name].shape != col.shape:
            raise ValueError("incompatible field shapes")
        result[name] = col
    return result


def fromrecords(
    recList,
    dtype=None,
    shape=None,
    formats=None,
    names=None,
    titles=None,
    aligned=False,
    byteorder=None,
):
    if isinstance(recList, np.ndarray) and recList.dtype.names:
        dtype = dtype or recList.dtype
        recList = recList.tolist()

    def rows_of(values):
        for entry in values:
            if (
                isinstance(entry, list)
                and entry
                and isinstance(entry[0], (tuple, list))
            ):
                yield list(rows_of(entry))
            else:
                yield tuple(entry)

    rows = list(rows_of(recList))
    if dtype is None and formats is None:
        leaves = rows
        while leaves and isinstance(leaves[0], list):
            leaves = [record for group in leaves for record in group]
        formats = [np.asarray(col).dtype for col in zip(*leaves, strict=True)]
    dt = _spec(dtype, formats, names, titles, aligned, byteorder)
    a = np.array(rows, dtype=dt)
    if shape is not None:
        a = a.reshape(shape)
    return a.view(recarray)


def fromstring(
    datastring,
    dtype=None,
    shape=None,
    offset=0,
    formats=None,
    names=None,
    titles=None,
    aligned=False,
    byteorder=None,
):
    dt = _spec(dtype, formats, names, titles, aligned, byteorder)
    count = (
        -1 if shape is None else size_of((shape,) if isinstance(shape, int) else shape)
    )
    a = np.frombuffer(datastring, dt, count, offset)
    return (a if shape is None else a.reshape(shape)).view(recarray)


def fromfile(
    fd,
    dtype=None,
    shape=None,
    offset=0,
    formats=None,
    names=None,
    titles=None,
    aligned=False,
    byteorder=None,
):
    dt = _spec(dtype, formats, names, titles, aligned, byteorder)
    count = (
        -1 if shape is None else size_of((shape,) if isinstance(shape, int) else shape)
    )
    if hasattr(fd, "read"):
        # Record streams also accept binary file-like objects without fileno.
        if offset:
            fd.seek(offset, 1)
        data = bytearray(fd.read(-1 if count < 0 else count * dt.itemsize))
        a = np.frombuffer(data, dt, count=len(data) // dt.itemsize)
    else:
        a = np.fromfile(fd, dt, count, offset=offset)
    if count >= 0 and a.size != count:
        raise ValueError("not enough data for requested shape")
    return (a if shape is None else a.reshape(shape)).view(recarray)


def array(
    obj,
    dtype=None,
    shape=None,
    offset=0,
    strides=None,
    formats=None,
    names=None,
    titles=None,
    aligned=False,
    byteorder=None,
    copy=True,
):
    opts = dict(
        dtype=dtype,
        shape=shape,
        formats=formats,
        names=names,
        titles=titles,
        aligned=aligned,
        byteorder=byteorder,
    )
    if isinstance(obj, np.ndarray):
        dt = _spec(
            obj.dtype if dtype is None and formats is None else dtype,
            formats,
            names,
            titles,
            aligned,
            byteorder,
        )
        if (
            formats is not None
            and dt.itemsize != obj.itemsize
            and not obj.dtype.hasobject
        ):
            a = obj.view(dt)
            if copy:
                a = a.copy()
        else:
            a = np.array(obj, dt, copy=copy)
        return (a.reshape(shape) if shape is not None else a).view(recarray)
    if obj is None:
        return recarray(
            shape,
            _spec(dtype, formats, names, titles, aligned, byteorder),
            strides=strides,
        )
    if hasattr(obj, "read"):
        return fromfile(obj, offset=offset, **opts)
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return fromstring(obj, offset=offset, **opts)
    if len(obj) and isinstance(obj[0], tuple):
        return fromrecords(obj, **opts)
    return fromarrays(obj, **opts)


def __dir__():
    return sorted(set(__all__) | {key for key in globals() if key.startswith("__")})
