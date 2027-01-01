# Adapted from NumPy 2.4.4. See licenses/NUMPY-MA.txt.
# SPDX-License-Identifier: BSD-3-Clause

"""Attribute access to masked record columns."""

from .core import MaskedArray, nomask
from .. import rec, genfromtxt


class MaskedRecords(MaskedArray):
    def __init__(self, data, mask=nomask, dtype=None, **options):
        if isinstance(data, (int, tuple)) and dtype is not None:
            data = rec.recarray(data, dtype=dtype)
            dtype = None
        super().__init__(data, mask=mask, dtype=dtype, **options)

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
        return cls(data, mask=mask)


mrecarray = MaskedRecords


def fromarrays(arraylist, *args, mask=nomask, **kw):
    from .core import getdata, getmaskarray

    values = rec.fromarrays([getdata(x) for x in arraylist], *args, **kw)
    result = MaskedRecords(values, mask=mask)
    if mask is nomask:
        for name, x in zip(values.dtype.names, arraylist):
            result._mask[name] = getmaskarray(x)
    return result


def fromrecords(reclist, *args, mask=nomask, **kw):
    return MaskedRecords(rec.fromrecords(reclist, *args, **kw), mask=mask)


def fromtextfile(
    fname, delimiter=None, commentchar="#", missingchar="", varnames=None, vartypes=None
):
    a = genfromtxt(
        fname,
        dtype=vartypes,
        names=True if varnames is None else varnames,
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
