# Adapted from NumPy 2.4.4. See licenses/NUMPY-MA.txt.
# SPDX-License-Identifier: BSD-3-Clause

"""Attribute access to masked record columns."""

import builtins

from .core import MaskedArray, nomask, masked, np
from .. import rec, genfromtxt


class MaskedRecords(MaskedArray):
    def __new__(cls, data, mask=nomask, dtype=None, **options):
        if isinstance(data, (int, tuple)) and (
            dtype is not None or "formats" in options
        ):
            formats = options.pop("formats", None)
            if isinstance(formats, type):
                formats = [formats]
            data = rec.recarray(
                data, dtype=dtype, formats=formats, names=options.pop("names", None)
            )
            dtype = None
        self = super().__new__(cls, data, mask=mask, dtype=dtype, **options)
        self._baseclass = rec.recarray
        return self

    def __array_finalize__(self, source):
        super().__array_finalize__(source)
        self._baseclass = rec.recarray

    @property
    def fieldmask(self):
        return self._mask

    @fieldmask.setter
    def fieldmask(self, value):
        self.mask = value

    def view(self, dtype=None, type=None, fill_value=None):
        if dtype is not None and not (
            isinstance(dtype, builtins.type) and issubclass(dtype, np.ndarray)
        ):
            if np.dtype(dtype).names is None and type is None:
                type = MaskedArray
            result = super().view(dtype, type, fill_value)
            if isinstance(result, MaskedRecords):
                result._fill_value = fill_value
            return result
        return super().view(dtype, type, fill_value)

    def __getitem__(self, key):
        if isinstance(key, str):
            raw = np.asarray(self)[key]
            flags = self._mask[key] if self._mask is not nomask else nomask
            fill = None if self._fill_value is None else self._fill_value[key]
            value = MaskedArray(
                raw, mask=flags, fill_value=fill, hard_mask=self.hardmask
            )
            return value[()] if not value.ndim else value
        if isinstance(key, (int, np.integer)) and self.ndim == 1:
            key = (key, ...)
        return super().__getitem__(key)

    def __setitem__(self, key, value):
        if self.hardmask and not isinstance(key, str):
            raise NotImplementedError(
                "hard masks on structured arrays are not supported"
            )
        if isinstance(key, str) and value is masked:
            self.data[key] = self.fill_value[self.dtype.names.index(key)]
            self._mask[key] = True
            return
        super().__setitem__(key, value)

    def __getattr__(self, k):
        dt = self.__dict__.get("_dtype")
        if dt is not None and k in (dt.names or ()):
            return self[k]
        raise AttributeError(k)

    def __setattr__(self, k, value):
        dt = self.__dict__.get("_dtype")
        if dt is not None and k in (dt.names or ()):
            self[k] = value
        else:
            super().__setattr__(k, value)

    def _wrap(self, data, mask):
        cls = MaskedRecords if data.dtype.names else MaskedArray
        return cls(
            data,
            mask=mask,
            hard_mask=self.hardmask,
            fill_value=self.fill_value if data.dtype == self.dtype else None,
        )


mrecarray = MaskedRecords


def fromarrays(arraylist, *args, mask=nomask, **kw):
    from .core import getdata, getmaskarray

    fill_value = kw.pop("fill_value", None)
    values = rec.fromarrays([getdata(x) for x in arraylist], *args, **kw)
    result = MaskedRecords(values, mask=mask, fill_value=fill_value)
    if mask is nomask:
        for name, x in zip(values.dtype.names, arraylist):
            result._mask[name] = getmaskarray(x)
    return result


def fromrecords(reclist, *args, mask=nomask, **kw):
    if isinstance(reclist, MaskedArray):
        if mask is nomask:
            mask = reclist._mask
        reclist = reclist.filled()
    return MaskedRecords(rec.fromrecords(reclist, *args, **kw), mask=mask)


def fromtextfile(
    fname, delimiter=None, commentchar="#", missingchar="", varnames=None, vartypes=None
):
    from .._text import _open

    with _open(fname, "r", None) as stream:
        lines = (
            s.strip()
            for s in stream
            if s.strip() and not s.lstrip().startswith(commentchar)
        )
        header = next(lines).split(delimiter)
        rows = list(lines)
    if varnames is None:
        varnames = [s.strip("' ") for s in header]
    elif isinstance(varnames, str):
        varnames = varnames.split(",") if "," in varnames else list(varnames)
    a = genfromtxt(
        rows,
        dtype=vartypes,
        names=varnames[: len(header)],
        delimiter=delimiter,
        comments=commentchar,
        missing_values=missingchar,
        usemask=True,
    )
    return MaskedRecords(a)


def addfield(mrecord, newfield, newfieldname=None):
    from ..lib.recfunctions import append_fields

    return append_fields(
        mrecord,
        newfieldname or "f" + str(len(mrecord.dtype.names)),
        newfield,
        asrecarray=True,
    )


__all__ = "MaskedRecords mrecarray fromrecords fromarrays fromtextfile addfield".split()
