# Adapted from NumPy 2.4.4, numpy/lib/recfunctions.py. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import sys

np = sys.modules[__package__.rpartition(".")[0]]

__all__ = "append_fields apply_along_fields assign_fields_by_name drop_fields find_duplicates flatten_descr get_fieldstructure get_names get_names_flat join_by merge_arrays rec_append_fields rec_drop_fields rec_join recursive_fill_fields rename_fields repack_fields require_fields stack_arrays structured_to_unstructured unstructured_to_structured".split()


def _wrap(data, usemask, asrecarray, mask=False):
    if usemask:
        cls = np.ma.mrecords.MaskedRecords if asrecarray else np.ma.MaskedArray
        return cls(data, mask=mask, copy=False)
    return data.view(np.recarray) if asrecarray else data


def _layout(dt, offset=0):
    if dt.names is not None:
        for name in dt.names:
            field, start = dt.fields[name]
            yield from _layout(field, offset + start)
    elif dt.subdtype:
        for i in range(np._layout.size_of(dt.shape)):
            yield from _layout(dt.base, offset + i * dt.base.itemsize)
    else:
        yield dt, offset


def structured_to_unstructured(arr, dtype=None, copy=False, casting="unsafe"):
    a = np.asarray(arr)
    if a.dtype.names is None:
        raise ValueError("expected a structured array")
    fields = list(_layout(a.dtype))
    if not fields:
        if dtype is not None:
            raise NotImplementedError("no fields to convert")
        raise ValueError("expected a structured array with fields")
    types, offsets = zip(*fields)
    dt = np.dtype(dtype) if dtype is not None else np.result_type(*types)
    if any(not np.can_cast(t, dt, casting) for t in types):
        raise TypeError("incompatible fields")
    step = offsets[1] - offsets[0] if len(fields) > 1 else dt.itemsize
    shape = a.shape + (len(fields),)
    if (
        not copy
        and not a.dtype.hasobject
        and all(
            t == dt and start == offsets[0] + i * step
            for i, (t, start) in enumerate(fields)
        )
    ):
        out = a._byte_view(dt, shape, a.strides + (step,), offsets[0])
    else:
        out = np.empty(shape, dt)
        for i, (t, start) in enumerate(fields):
            out[..., i] = a._field(t, start)
    if isinstance(arr, (np.recarray, np.memmap)):
        out = out.view(type(arr))
    return out


def unstructured_to_structured(
    arr, dtype=None, names=None, align=False, copy=False, casting="unsafe"
):
    a = np.asarray(arr)
    if a.ndim == 0:
        raise ValueError("expected an array with a field dimension")
    n = a.shape[-1]
    if not n:
        raise NotImplementedError("no fields to convert")
    if names is not None and dtype is not None:
        raise ValueError("specify names or dtype")
    if dtype is None:
        if names is None:
            names = ["f" + str(i) for i in range(n)]
        if len(names) != n:
            raise ValueError("number of fields does not match")
        dtype = [(name, a.dtype) for name in names]
    dt = np.dtype(dtype, align=align)
    if not dt.names:
        raise ValueError("expected a structured dtype")
    layout = list(_layout(dt))
    if len(layout) != n:
        raise ValueError("number of fields does not match")
    if (
        not copy
        and not a.dtype.hasobject
        and a.strides[-1] == a.itemsize
        and dt.itemsize == n * a.itemsize
        and all(
            t == a.dtype and offset == i * a.itemsize
            for i, (t, offset) in enumerate(layout)
        )
    ):
        return a._byte_view(dt, a.shape[:-1], a.strides[:-1])
    out = np.empty(a.shape[:-1], dt)
    for i, (t, offset) in enumerate(layout):
        if not np.can_cast(a.dtype, t, casting):
            raise TypeError("incompatible field cast")
        out._field(t, offset)[...] = a[..., i]
    return out


def rename_fields(base, namemapper):
    def rename(dt):
        if not dt.names:
            return dt
        return np.dtype(
            dict(
                names=[namemapper.get(k, k) for k in dt.names],
                formats=[rename(dt[k]) for k in dt.names],
                offsets=[dt.fields[k][1] for k in dt.names],
                itemsize=dt.itemsize,
            )
        )

    return base.view(rename(base.dtype))


def repack_fields(a, align=False, recurse=False):
    if isinstance(a, np.dtype):
        if not a.names:
            return a
        packed = np.dtype(
            [
                (k, repack_fields(a[k], align, True) if recurse else a[k])
                for k in a.names
            ],
            align=align,
        )
        return np.dtype((np.record, packed)) if a.type is np.record else packed
    return a.astype(repack_fields(a.dtype, align, recurse), copy=False)


def drop_fields(base, drop_names, usemask=True, asrecarray=False):
    drops = {drop_names} if isinstance(drop_names, str) else set(drop_names)

    def keep(dt):
        if dt.names is None:
            return dt
        fields = []
        for k in dt.names:
            if k not in drops:
                sub = keep(dt[k])
                if sub is not None:
                    fields.append((k, sub))
        return np.dtype(fields) if fields else None

    dt = keep(base.dtype)
    if dt is None:
        dt = np.dtype([])
    out = require_fields(np.asarray(base), dt)
    mask = np.ma.getmask(base)
    if mask is not np.ma.nomask:
        mask = require_fields(mask, np.ma.make_mask_descr(dt))
    return _wrap(out, usemask, asrecarray, mask)


def rec_drop_fields(base, drop_names):
    return drop_fields(base, drop_names, False, True)


def _combine(columns, fill_value, usemask, asrecarray):
    n = max(len(col) for _, col in columns)
    dt = np.dtype([(k, col.dtype) for k, col in columns])
    out = np.empty(n, dt)
    mask = np.zeros(n, np.ma.make_mask_descr(dt))
    for k, col in columns:
        out[k][: len(col)] = np.asarray(col)
        mask[k][: len(col)] = np.ma.getmaskarray(col)
        if len(col) < n:
            out[k][len(col) :] = fill_value
            mask[k][len(col) :] = True
    return _wrap(out, usemask, asrecarray, mask)


def append_fields(
    base, names, data, dtypes=None, fill_value=-1, usemask=True, asrecarray=False
):
    if isinstance(names, str):
        names, data = [names], [data]
    if not isinstance(dtypes, (list, tuple)):
        dtypes = [dtypes] * len(names)
    cols = (
        [(k, base[k]) for k in base.dtype.names] if base.dtype.names else [("f0", base)]
    )
    cols.extend(
        (k, np.asanyarray(v, dtype=dt))
        for k, v, dt in zip(names, data, dtypes, strict=True)
    )
    return _combine(cols, fill_value, usemask, asrecarray)


def rec_append_fields(base, names, data, dtypes=None):
    return append_fields(base, names, data, dtypes, usemask=False, asrecarray=True)


def merge_arrays(
    seqarrays, fill_value=-1, flatten=False, usemask=False, asrecarray=False
):
    arrays = (
        [seqarrays]
        if isinstance(seqarrays, (np.ndarray, np.void, np.record))
        else list(seqarrays)
    )
    cols = []

    def append(a):
        if a.dtype.names is None:
            cols.append(("f" + str(len(cols)), a))
        else:
            for k in a.dtype.names:
                if flatten and a.dtype[k].names is not None:
                    append(a[k])
                else:
                    cols.append((k, a[k]))

    for a in arrays:
        a = np.asanyarray(a).ravel()
        if flatten or len(arrays) == 1 or len(a.dtype.names or ()) == 1:
            append(a)
        else:
            cols.append(("f" + str(len(cols)), a))
    return _combine(cols, fill_value, usemask, asrecarray)


def _prefill(result, defaults):
    for k in result.dtype.names:
        dt = result[k].dtype
        val = (defaults or {}).get(k, np.ma.default_fill_value(dt))
        result[k] = dt.convert(val, casting=True)


def stack_arrays(
    arrays, defaults=None, usemask=True, asrecarray=False, autoconvert=False
):
    if isinstance(arrays, np.ndarray):
        return arrays
    arrays = [np.asanyarray(a) for a in arrays]
    if len(arrays) == 1:
        return arrays[0]
    if not any(a.dtype.names for a in arrays):
        return np.ma.concatenate(arrays) if usemask else np.concatenate(arrays)
    fields = {}
    labels = {}
    columns = []
    for a in arrays:
        names = a.dtype.names or ("f" + str(len(fields)),)
        columns.append({k: a[k] if a.dtype.names else a for k in names})
        for k in names:
            dt = a.dtype[k] if a.dtype.names else a.dtype
            if k in fields and fields[k] != dt:
                if not autoconvert:
                    raise TypeError("incompatible field types")
                dt = np.promote_types(fields[k], dt)
            fields[k] = dt
            labels.setdefault(k, a.dtype._field_name(k) if a.dtype.names else k)
    result = np.empty(
        sum(len(a) for a in arrays), [(labels[k], dt) for k, dt in fields.items()]
    )
    mask = np.ones(result.shape, np.ma.make_mask_descr(result.dtype))
    _prefill(result, defaults)
    start = 0
    for a, cols in zip(arrays, columns):
        stop = start + len(a)
        for k, source in cols.items():
            result[k][start:stop] = np.asarray(source)
            mask[k][start:stop] = np.ma.getmaskarray(source)
        start = stop
    return _wrap(result, usemask, asrecarray, mask)


def find_duplicates(a, key=None, ignoremask=True, return_index=False):
    data = a
    if key is not None:
        for field in get_fieldstructure(a.dtype)[key] + [key]:
            data = data[field]
    buckets = {}

    def token(value):
        if isinstance(value, (tuple, list)):
            return tuple(token(x) for x in value)
        return (value is None, value)

    for i, x in enumerate(data.tolist()):
        if ignoremask and any(v is None for v in np.ma.core._flat(x)):
            continue
        buckets.setdefault(token(x), []).append(i)
    idx = np.asarray(
        [i for x in sorted(buckets) if len(buckets[x]) > 1 for i in buckets[x]], int
    )
    return (a[idx], idx) if return_index else a[idx]


def join_by(
    key,
    r1,
    r2,
    jointype="inner",
    r1postfix="1",
    r2postfix="2",
    defaults=None,
    usemask=True,
    asrecarray=False,
):
    keys = [key] if isinstance(key, str) else list(key)
    if jointype not in ("inner", "outer", "leftouter"):
        raise ValueError("invalid join type")
    if len(set(keys)) != len(keys) or any(
        not set(keys) <= set(r.dtype.names) for r in (r1, r2)
    ):
        raise ValueError("invalid join key")

    output_keys = [k for k in r1.dtype.names if k in keys]

    def index(r):
        fields = r.dtype.names
        return {
            tuple(row[fields.index(k)] for k in keys): i
            for i, row in enumerate(np.asarray(r).tolist())
        }

    left, right = index(r1), index(r2)
    rows = sorted(
        left.keys() & right.keys()
        if jointype == "inner"
        else left.keys() | right.keys()
        if jointype == "outer"
        else left
    )
    fields = [(k, np.promote_types(r1.dtype[k], r2.dtype[k])) for k in output_keys]
    mappings = [{}, {}]
    for k in dict.fromkeys(r1.dtype.names + r2.dtype.names):
        if k in keys:
            continue
        overlap = k in r1.dtype.names and k in r2.dtype.names
        for r, suffix, mapping in zip((r1, r2), (r1postfix, r2postfix), mappings):
            if k in r.dtype.names:
                name = k + suffix if overlap else k
                mapping[k] = name
                fields.append((name, r.dtype[k]))
    out = np.empty(len(rows), fields)
    mask = np.ones(out.shape, np.ma.make_mask_descr(out.dtype))
    _prefill(out, defaults)
    for j, row in enumerate(rows):
        for k, v in zip(keys, row):
            out[k][j] = v
            mask[k][j] = False
        for r, idx, columns in zip((r1, r2), (left, right), mappings):
            if row in idx:
                for k, new in columns.items():
                    out[new][j] = np.asarray(r)[k][idx[row]]
                    mask[new][j] = (
                        np.ma.getmaskarray(r[k])[idx[row]]
                        if np.ma.isMaskedArray(r)
                        else False
                    )
    return _wrap(out, usemask, asrecarray, mask)


def rec_join(
    key, r1, r2, jointype="inner", r1postfix="1", r2postfix="2", defaults=None
):
    return join_by(key, r1, r2, jointype, r1postfix, r2postfix, defaults, False, True)


# numpy/lib/recfunctions.py
def _get_fieldspec(dtype):
    """
    Produce a list of name/dtype pairs corresponding to the dtype fields

    Similar to dtype.descr, but the second item of each tuple is a dtype, not a
    string. As a result, this handles subarray dtypes

    Can be passed to the dtype constructor to reconstruct the dtype, noting that
    this (deliberately) discards field offsets.

    Examples
    --------
    >>> import numpy as np
    >>> dt = np.dtype([(('a', 'A'), np.int64), ('b', np.double, 3)])
    >>> dt.descr
    [(('a', 'A'), '<i8'), ('b', '<f8', (3,))]
    >>> _get_fieldspec(dt)
    [(('a', 'A'), dtype('int64')), ('b', dtype(('<f8', (3,))))]

    """
    if dtype.names is None:
        # .descr returns a nameless field, so we should too
        return [("", dtype)]
    else:
        fields = ((name, dtype.fields[name]) for name in dtype.names)
        # keep any titles, if present
        return [(name if len(f) == 2 else (f[2], name), f[0]) for name, f in fields]


def get_names(adtype):
    """Returns the field names of the input datatype as a tuple."""
    listnames = []
    names = adtype.names
    for name in names:
        current = adtype[name]
        if current.names is not None:
            listnames.append((name, tuple(get_names(current))))
        else:
            listnames.append(name)
    return tuple(listnames)


def get_names_flat(adtype):
    """Returns the field names of the input datatype as a tuple."""
    listnames = []
    names = adtype.names
    for name in names:
        listnames.append(name)
        current = adtype[name]
        if current.names is not None:
            listnames.extend(get_names_flat(current))
    return tuple(listnames)


def _zip_dtype(seqarrays, flatten=False):
    newdtype = []
    if flatten:
        for a in seqarrays:
            newdtype.extend(flatten_descr(a.dtype))
    else:
        for a in seqarrays:
            current = a.dtype
            if current.names is not None and len(current.names) == 1:
                # special case - dtypes of 1 field are flattened
                newdtype.extend(_get_fieldspec(current))
            else:
                newdtype.append(("", current))
    return np.dtype(newdtype)


def _zip_descr(seqarrays, flatten=False):
    """
    Combine the dtype description of a series of arrays.

    Parameters
    ----------
    seqarrays : sequence of arrays
        Sequence of arrays
    flatten : {boolean}, optional
        Whether to collapse nested descriptions.
    """
    return _zip_dtype(seqarrays, flatten=flatten).descr


def get_fieldstructure(adtype, lastname=None, parents=None):
    """Returns a dictionary with fields indexing lists of their parent fields."""
    if parents is None:
        parents = {}
    names = adtype.names
    for name in names:
        current = adtype[name]
        if current.names is not None:
            if lastname:
                parents[name] = [lastname]
            else:
                parents[name] = []
            parents.update(get_fieldstructure(current, name, parents))
        else:
            lastparent = list(parents.get(lastname, []) or [])
            if lastparent:
                lastparent.append(lastname)
            elif lastname:
                lastparent = [lastname]
            parents[name] = lastparent or []
    return parents


def flatten_descr(ndtype):
    """Flatten a structured data-type description."""
    names = ndtype.names
    if names is None:
        return (("", ndtype),)
    else:
        descr = []
        for field in names:
            typ, _ = ndtype.fields[field]
            if typ.names is not None:
                descr.extend(flatten_descr(typ))
            else:
                descr.append((field, typ))
        return tuple(descr)


def recursive_fill_fields(input, output):
    """Copy common fields into the output."""
    newdtype = output.dtype
    for field in newdtype.names:
        try:
            current = input[field]
        except (KeyError, ValueError):
            continue
        if current.dtype.names is not None:
            recursive_fill_fields(current, output[field])
        else:
            output[field][: len(current)] = current
    return output


def assign_fields_by_name(dst, src, zero_unassigned=True):
    """Assigns values from one structured array to another by field name."""
    if dst.dtype.names is None:
        dst[...] = src
        return
    for name in dst.dtype.names:
        if name not in src.dtype.names:
            if zero_unassigned:
                dst[name] = 0
        else:
            assign_fields_by_name(dst[name], src[name], zero_unassigned)


def apply_along_fields(func, arr):
    """Apply function 'func' as a reduction across fields of a structured array."""
    if arr.dtype.names is None:
        raise ValueError("arr must be a structured array")
    uarr = structured_to_unstructured(arr)
    return func(uarr, axis=-1)


def require_fields(array, required_dtype):
    """Casts a structured array to a new dtype using assignment by field-name."""
    out = np.empty(array.shape, dtype=required_dtype)
    assign_fields_by_name(out, array)
    return out


# NumPy 2.4.4 array-function protocol exports.
from .._dispatch import install as _install_dispatch

_install_dispatch(
    globals(),
    [
        "append_fields",
        "apply_along_fields",
        "assign_fields_by_name",
        "drop_fields",
        "find_duplicates",
        "join_by",
        "merge_arrays",
        "rec_append_fields",
        "rec_drop_fields",
        "rec_join",
        "recursive_fill_fields",
        "rename_fields",
        "repack_fields",
        "require_fields",
        "stack_arrays",
        "structured_to_unstructured",
        "unstructured_to_structured",
    ],
)
