# Adapted from NumPy 2.4.4, numpy/lib/_npyio_impl.py. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import warnings
import operator
from ._core._multiarray_umath import _load_from_filelike
import os
import re
import sys
from contextlib import nullcontext
from ._array import asarray
from ._dtype import dtype as descriptor
from .lib._iotools import LineSplitter, NameValidator

np = sys.modules[__package__]


def _open(f, mode, encoding):
    if not isinstance(f, (str, bytes, os.PathLike)):
        return nullcontext(f)
    name = os.fsdecode(f)
    if name.endswith(".gz"):
        from gzip import open as opener
    elif name.endswith(".bz2"):
        from bz2 import open as opener
    else:
        opener = open
    return opener(f, mode + "t", encoding=encoding if encoding != "bytes" else "latin1")


def _parse(s, dt):
    if dt.kind == "b":
        if s.lower() in ("true", "false"):
            return s.lower() == "true"
        return bool(int(s))
    if dt.kind in "iu":
        return int(s)
    if dt.kind == "f":
        return dt.convert(s)
    if dt.kind == "c":
        return complex(s)
    return dt.convert(s)


def _guess(items):
    for t in (bool, int, float, complex):
        try:
            if t is bool and not all(v.lower() in ("true", "false") for v in items):
                continue
            for v in items:
                _parse(v, descriptor(t))
            return descriptor(t)
        except (ValueError, TypeError):
            pass
    return descriptor("U" + str(max([1] + list(map(len, items)))))


def _read_text(
    file,
    dtype,
    comments,
    delimiter,
    converters,
    skip,
    footer,
    usecols,
    unpack,
    ndmin,
    encoding,
    limit,
    *,
    names=None,
    missing=None,
    fill=None,
    loose=False,
    invalid_raise=True,
    usemask=False,
    case_sensitive=True,
    deletechars=None,
    replace_space="_",
    excludelist=None,
    defaultfmt="f%i",
    strip=True,
):
    if ndmin not in (0, 1, 2):
        raise ValueError("ndmin must be 0, 1 or 2")
    if limit is not None and footer:
        raise ValueError("skip_footer and max_rows cannot be combined")
    splitter = LineSplitter(
        delimiter, comments if isinstance(comments, str) else None, autostrip=strip
    )
    rows = []
    if isinstance(names, str):
        names = names.split(",")
    with _open(file, "r", encoding) as f:
        for i, line in enumerate(f):
            if i < skip:
                continue
            if isinstance(line, bytes):
                line = line.decode(
                    "latin1" if encoding == "bytes" else encoding or "utf8"
                )
            if not line.strip():
                continue
            if (
                names is True
                and isinstance(comments, str)
                and line.lstrip().startswith(comments)
            ):
                line = line.lstrip()[len(comments) :].lstrip()
            if comments and not isinstance(comments, str):
                for token in comments:
                    line = line.split(token, 1)[0]
            cells = splitter(line)
            if not cells:
                continue
            if names is True:
                names = cells
                continue
            if limit is not None and len(rows) >= limit:
                break
            rows.append(cells)
    if footer:
        rows = rows[:-footer]
    if names is True:
        names = None
    if names is not None:
        names = list(
            NameValidator(
                excludelist=excludelist,
                deletechars=deletechars,
                case_sensitive=case_sensitive,
                replace_space=replace_space,
            )(names, defaultfmt=defaultfmt)
        )
    width = len(rows[0]) if rows else (len(names) if names else 1)
    if usecols is None:
        columns = list(range(width))
    else:
        if isinstance(usecols, str):
            usecols = usecols.split(",")
        if isinstance(usecols, int):
            usecols = [usecols]
        columns = [
            names.index(k) if isinstance(k, str) else k if k >= 0 else width + k
            for k in usecols
        ]
    if any(k < 0 or k >= width for k in columns):
        raise ValueError("invalid column index")
    selected = []
    for row in rows:
        if (usecols is None and len(row) != width) or any(
            k >= len(row) for k in columns
        ):
            if invalid_raise:
                raise ValueError("inconsistent column count")
            continue
        selected.append([row[k] for k in columns])
    if names:
        names = [names[k] for k in columns]
    dt = descriptor(dtype) if dtype is not None else None
    nested = None
    if dt is not None and dt.names:
        names = names or list(dt.names)
        dtypes = [dt.fields[k][0] for k in dt.names]
        if any(t.names or t.subdtype for t in dtypes):
            from .lib._iotools import flatten_dtype

            nested = dt
            dtypes = flatten_dtype(dt, flatten_base=True)
            names = None
        if len(dtypes) != len(columns):
            raise ValueError("column count does not match fields")
    else:
        dtypes = [dt] * len(columns)

    def option(x, j):
        if isinstance(x, dict):
            key = names[j] if names else columns[j]
            return x.get(key, x.get(columns[j], x.get(None)))
        if isinstance(x, (tuple, list)):
            return x[j] if j < len(x) else None
        return x

    masks = []
    for j, typ in enumerate(dtypes):
        token = option(missing, j)
        tokens = [""] + (
            [str(v) for v in token]
            if isinstance(token, (tuple, list))
            else [str(token)]
            if token is not None
            else []
        )
        masks.append([row[j].strip() in tokens for row in selected])
        if typ is None:
            dtypes[j] = _guess(
                [row[j] for i, row in enumerate(selected) if not masks[-1][i]]
            )
    if nested is not None:
        dt = nested
    elif not names and len(set(dtypes)) > 1:
        names = [defaultfmt % i for i in range(len(columns))]
    if nested is not None:

        def record(t, cells):
            if t.names:
                return tuple(record(t[name], cells) for name in t.names)
            if t.subdtype:
                return tuple(
                    record(t.base, cells) for _ in range(t.itemsize // t.base.itemsize)
                )
            return next(cells)
    elif names:
        dt = descriptor(list(zip(names, dtypes, strict=True)))
    elif dtypes:
        dt = dtypes[0]
    values = []
    for i, row in enumerate(selected):
        result = []
        for j, (cell, t) in enumerate(zip(row, dtypes)):
            converter = option(converters, j)
            try:
                if converter is not None:
                    value = converter(
                        cell.encode("latin1") if encoding == "bytes" else cell
                    )
                elif masks[j][i] and (missing is not None or loose):
                    raise ValueError("missing")
                elif t.kind in "SU" and not t.itemsize:
                    value = cell
                else:
                    value = _parse(cell, t)
            except (ValueError, TypeError, OverflowError):
                if not loose and not masks[j][i]:
                    raise
                if not loose and missing is None:
                    raise
                value = option(fill, j)
                if value is None:
                    value = {
                        "b": False,
                        "i": -1,
                        "u": 0,
                        "f": np.nan,
                        "c": complex(np.nan),
                        "U": "",
                        "S": b"",
                    }.get(t.kind, 0)
            result.append(value)
        values.append(
            record(nested, iter(result))
            if nested is not None
            else tuple(result)
            if names
            else result
        )
    if nested is not None:
        names = dt.names
    x = asarray(values, dt)
    if not names and not values:
        x = x.reshape(0, len(columns))
    if ndmin == 0:
        x = x.squeeze()
    elif ndmin == 1 and x.ndim > 1 and 1 in x.shape:
        x = x.ravel()
    elif ndmin == 2 and x.ndim == 1:
        x = x.reshape(-1, 1)
    if usemask:
        mask = asarray(masks, bool).T
        if names:
            mask = asarray(
                [tuple(row) for row in mask.tolist()], [(n, bool) for n in names]
            )
        x = np.ma.array(x, mask=mask.reshape(x.shape))
    if unpack and names:
        return [x[name] for name in names]
    return x.T if unpack else x


def _ensure_ndmin_ndarray_check_param(ndmin):

    # Check correctness of the values of `ndmin`
    if ndmin not in [0, 1, 2]:
        raise ValueError(f"Illegal value of ndmin keyword: {ndmin}")


def _ensure_ndmin_ndarray(a, *, ndmin: int):

    # Verify that the array has at least dimensions `ndmin`.
    # Tweak the size and shape of the arrays - remove extraneous dimensions
    if a.ndim > ndmin:
        a = np.squeeze(a)
    # and ensure we have the minimum number of dimensions asked for
    # - has to be in this order for the odd case ndmin=1, a.squeeze().ndim=0
    if a.ndim < ndmin:
        if ndmin == 1:
            a = np.atleast_1d(a)
        elif ndmin == 2:
            a = np.atleast_2d(a).T

    return a


def _check_nonneg_int(value, name="argument"):
    try:
        operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer") from None
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")


def _preprocess_comments(iterable, comments, encoding):

    for line in iterable:
        if isinstance(line, bytes):
            # Need to handle conversion here, or the splitting would fail
            line = line.decode(encoding)

        for c in comments:
            line = line.split(c, 1)[0]

        yield line


def _read(
    fname,
    *,
    delimiter=",",
    comment="#",
    quote='"',
    imaginary_unit="j",
    usecols=None,
    skiplines=0,
    max_rows=None,
    converters=None,
    ndmin=None,
    unpack=False,
    dtype=np.float64,
    encoding=None,
):

    # Handle special 'bytes' keyword for encoding
    byte_converters = False
    if encoding == "bytes":
        encoding = None
        byte_converters = True

    if dtype is None:
        raise TypeError("a dtype must be provided.")
    dtype = np.dtype(dtype)

    if usecols is not None:
        # Allow usecols to be a single int or a sequence of ints, the C-code
        # handles the rest
        try:
            usecols = list(usecols)
        except TypeError:
            usecols = [usecols]

    _ensure_ndmin_ndarray_check_param(ndmin)

    if comment is None:
        comments = None
    else:
        # assume comments are a sequence of strings
        if "" in comment:
            raise ValueError(
                "comments cannot be an empty string. Use comments=None to "
                "disable comments."
            )
        comments = tuple(comment)
        comment = None
        if len(comments) == 0:
            comments = None  # No comments at all
        elif len(comments) == 1:
            # If there is only one comment, and that comment has one character,
            # the normal parsing can deal with it just fine.
            if isinstance(comments[0], str) and len(comments[0]) == 1:
                comment = comments[0]
                comments = None
        # Input validation if there are multiple comment characters
        elif delimiter in comments:
            raise TypeError(
                f"Comment characters '{comments}' cannot include the "
                f"delimiter '{delimiter}'"
            )

    # comment is now either a 1 or 0 character string or a tuple:
    if comments is not None:
        # Note: An earlier version support two character comments (and could
        #       have been extended to multiple characters, we assume this is
        #       rare enough to not optimize for.
        if quote is not None:
            raise ValueError(
                "when multiple comments or a multi-character comment is "
                "given, quotes are not supported.  In this case quotechar "
                "must be set to None."
            )

    if len(imaginary_unit) != 1:
        raise ValueError("len(imaginary_unit) must be 1.")

    _check_nonneg_int(skiplines)
    if max_rows is not None:
        _check_nonneg_int(max_rows)
    else:
        # Passing -1 to the C code means "read the entire file".
        max_rows = -1

    with _open(fname, "r", encoding) as data:
        filelike = isinstance(fname, (str, bytes, os.PathLike))
        encoding = encoding or getattr(data, "encoding", None) or "latin1"
        if comments is not None:
            data = _preprocess_comments(iter(data), comments, encoding)
            filelike = False
        # The Python reader discovers a common unit or width from all rows.
        arr = _load_from_filelike(
            data,
            delimiter=delimiter,
            comment=comment,
            quote=quote,
            imaginary_unit=imaginary_unit,
            usecols=usecols,
            skiplines=skiplines,
            max_rows=max_rows,
            converters=converters,
            dtype=dtype,
            encoding=encoding,
            filelike=filelike,
            byte_converters=byte_converters,
        )

    arr = _ensure_ndmin_ndarray(arr, ndmin=ndmin)

    if arr.shape:
        if arr.shape[0] == 0:
            warnings.warn(
                f'loadtxt: input contained no data: "{fname}"',
                category=UserWarning,
                stacklevel=3,
            )

    if unpack:
        # Unpack structured dtypes if requested:
        dt = arr.dtype
        if dt.names is not None:
            # For structured arrays, return an array for each field.
            return [arr[field] for field in dt.names]
        else:
            return arr.T
    else:
        return arr


def loadtxt(
    fname,
    dtype=float,
    comments="#",
    delimiter=None,
    converters=None,
    skiprows=0,
    usecols=None,
    unpack=False,
    ndmin=0,
    encoding=None,
    max_rows=None,
    *,
    quotechar=None,
    like=None,
):

    if dtype is None:
        dtype = np.float64

    comment = comments
    # Control character type conversions for Py3 convenience
    if comment is not None:
        if isinstance(comment, (str, bytes)):
            comment = [comment]
        comment = [x.decode("latin1") if isinstance(x, bytes) else x for x in comment]
    if isinstance(delimiter, bytes):
        delimiter = delimiter.decode("latin1")

    arr = _read(
        fname,
        dtype=dtype,
        comment=comment,
        delimiter=delimiter,
        converters=converters,
        skiplines=skiprows,
        usecols=usecols,
        unpack=unpack,
        ndmin=ndmin,
        encoding=encoding,
        max_rows=max_rows,
        quote=quotechar,
    )

    return arr


def genfromtxt(
    fname,
    dtype=float,
    comments="#",
    delimiter=None,
    skip_header=0,
    skip_footer=0,
    converters=None,
    missing_values=None,
    filling_values=None,
    usecols=None,
    names=None,
    excludelist=None,
    deletechars=None,
    replace_space="_",
    autostrip=False,
    case_sensitive=True,
    defaultfmt="f%i",
    unpack=None,
    usemask=False,
    loose=True,
    invalid_raise=True,
    max_rows=None,
    encoding=None,
    *,
    ndmin=0,
    like=None,
):
    return _read_text(
        fname,
        dtype,
        comments,
        delimiter,
        converters,
        skip_header,
        skip_footer,
        usecols,
        unpack,
        ndmin,
        encoding,
        max_rows,
        names=names,
        missing=missing_values,
        fill=filling_values,
        loose=loose,
        invalid_raise=invalid_raise,
        usemask=usemask,
        case_sensitive=case_sensitive,
        deletechars=deletechars,
        replace_space=replace_space,
        excludelist=excludelist,
        defaultfmt=defaultfmt,
        strip=autostrip,
    )


def savetxt(
    fname,
    X,
    fmt="%.18e",
    delimiter=" ",
    newline="\n",
    header="",
    footer="",
    comments="# ",
    encoding=None,
):
    x = asarray(X)
    if x.ndim not in (1, 2):
        raise ValueError("expected a vector or matrix")
    with _open(fname, "w", encoding) as f:

        def write(text):
            try:
                f.write(text)
            except TypeError:
                f.write(text.encode(encoding or "latin1"))

        if header:
            write(comments + header.replace("\n", "\n" + comments) + newline)
        for row in x.tolist():
            values = row if x.ndim == 2 or x.dtype.names else [row]
            if isinstance(fmt, str) and fmt.count("%") > 1:
                line = fmt % tuple(values)
            else:
                formats = [fmt] * len(values) if isinstance(fmt, str) else fmt
                fields = []
                for spec, v in zip(formats, values, strict=True):
                    if isinstance(v, complex):
                        fields.append(
                            " ("
                            + spec % v.real
                            + ("+" if v.imag >= 0 else "")
                            + spec % v.imag
                            + "j)"
                        )
                    else:
                        fields.append(spec % v)
                line = delimiter.join(fields)
            write(line + newline)
        if footer:
            write(comments + footer.replace("\n", "\n" + comments) + newline)


# numpy/lib/_npyio_impl.py
def fromregex(file, regexp, dtype, encoding=None):
    """Construct an array from a text file, using regular expression parsing."""
    own_fh = False
    if not hasattr(file, "read"):
        file = os.fspath(file)
        file = _open(file, "r", encoding)
        own_fh = True
    try:
        if not isinstance(dtype, np.dtype):
            dtype = np.dtype(dtype)
        if dtype.names is None:
            raise TypeError("dtype must be a structured datatype.")
        content = file.read()
        if isinstance(content, bytes) and isinstance(regexp, str):
            regexp = regexp.encode(encoding or "latin1")
        if not hasattr(regexp, "match"):
            regexp = re.compile(regexp)
        seq = regexp.findall(content)
        if seq and (not isinstance(seq[0], tuple)):
            newdtype = np.dtype(dtype[dtype.names[0]])
            output = np.array(seq, dtype=newdtype)
            output = output.view(dtype)
        else:
            output = np.array(seq, dtype=dtype)
        return output
    finally:
        if own_fh:
            file.close()
