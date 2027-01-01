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


def _leaves(a):
    if a.dtype.names:
        for name in a.dtype.names:
            yield from _leaves(a[name])
    else:
        yield a


def structured_to_unstructured(arr, dtype=None, copy=False, casting="unsafe"):
    a = np.asarray(arr)
    if not a.dtype.names:
        raise ValueError("expected a structured array")
    fields = list(_leaves(a))
    dt = np.dtype(dtype) if dtype is not None else np.result_type(*fields)
    for x in fields:
        if not np.can_cast(x.dtype, dt, casting):
            raise TypeError("incompatible fields")
    if not copy and all(x.dtype == dt and x.ndim == a.ndim for x in fields):
        starts = [x._storage.offset for x in fields]
        step = starts[1] - starts[0] if len(starts) > 1 else dt.itemsize
        if (
            step % dt.itemsize == 0
            and all(t % dt.itemsize == 0 for t in a.strides)
            and all(o == starts[0] + i * step for i, o in enumerate(starts))
        ):
            from .._storage import Buffer

            view = a._view(
                a.shape + (len(fields),),
                tuple(s // dt.itemsize for s in a.strides) + (step // dt.itemsize,),
                a._offset * a._storage.pitch // dt.itemsize,
            )
            view._dtype = dt
            view._storage = Buffer(
                dt, 0, a._storage.raw, starts[0], readonly=a._storage.readonly
            )
            return view
    return np.concatenate(
        [x.astype(dt).reshape(a.shape + (-1,)) for x in fields], axis=-1
    )


def unstructured_to_structured(
    arr, dtype=None, names=None, align=False, copy=False, casting="unsafe"
):
    a = np.asarray(arr)
    if a.ndim == 0:
        raise ValueError("expected an array with a field dimension")
    n = a.shape[-1]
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
    if (
        not copy
        and len(dt.names) == n
        and dt.itemsize == n * a.itemsize
        and all(
            dt.fields[name] == (a.dtype, i * a.itemsize)
            for i, name in enumerate(dt.names)
        )
        and a.flags.c_contiguous
    ):
        try:
            return a.view(dt).reshape(a.shape[:-1])
        except ValueError:
            pass
    out = np.empty(a.shape[:-1], dt)
    pos = 0
    for col in _leaves(out):
        if not np.can_cast(a.dtype, col.dtype, casting):
            raise TypeError("incompatible field cast")
        count = np._layout.size_of(col.shape[out.ndim :])
        col[...] = a[..., pos : pos + count].reshape(col.shape)
        pos += count
    if pos != n:
        raise ValueError("number of fields does not match")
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
        return np.dtype(
            [
                (k, repack_fields(a[k], align, True) if recurse else a[k])
                for k in a.names
            ],
            align=align,
        )
    return a.astype(repack_fields(a.dtype, align, recurse), copy=False)


def drop_fields(base, drop_names, usemask=True, asrecarray=False):
    drops = {drop_names} if isinstance(drop_names, str) else set(drop_names)
    keep = [k for k in base.dtype.names if k not in drops]
    if not keep:
        return None
    out = require_fields(np.asarray(base), [(k, base.dtype[k]) for k in keep])
    mask = np.ma.getmask(base)
    if mask is not np.ma.nomask:
        mask = mask[keep]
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
    arrays = [seqarrays] if isinstance(seqarrays, np.ndarray) else seqarrays
    cols = []
    for a in arrays:
        a = np.asanyarray(a).ravel()
        if a.dtype.names and (flatten or len(a.dtype.names) == 1):
            cols.extend((k, a[k]) for k in a.dtype.names)
        else:
            cols.append(("f" + str(len(cols)), a))
    return _combine(cols, fill_value, usemask, asrecarray)


def stack_arrays(
    arrays, defaults=None, usemask=True, asrecarray=False, autoconvert=False
):
    arrays = [np.asanyarray(a) for a in arrays]
    if not any(a.dtype.names for a in arrays):
        return np.ma.concatenate(arrays) if usemask else np.concatenate(arrays)
    fields = {}
    for a in arrays:
        for k in a.dtype.names:
            dt = a.dtype[k]
            if k in fields and fields[k] != dt:
                if not autoconvert:
                    raise TypeError("incompatible field types")
                dt = np.promote_types(fields[k], dt)
            fields[k] = dt
    result = np.empty(sum(len(a) for a in arrays), list(fields.items()))
    mask = np.ones(result.shape, np.ma.make_mask_descr(result.dtype))
    for k, t in fields.items():
        result[k] = (defaults or {}).get(k, np.ma.default_fill_value(t))
    start = 0
    for a in arrays:
        stop = start + len(a)
        for k in a.dtype.names:
            result[k][start:stop] = np.asarray(a[k])
            mask[k][start:stop] = np.ma.getmaskarray(a[k])
        start = stop
    return _wrap(result, usemask, asrecarray, mask)


def find_duplicates(a, key=None, ignoremask=True, return_index=False):
    data = a if key is None else a[key]
    buckets = {}
    for i, x in enumerate(data.tolist()):
        if x is not None or not ignoremask:
            buckets.setdefault(x, []).append(i)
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

    def index(r):
        return {tuple(r[k].item(i) for k in keys): i for i in range(len(r))}

    left, right = index(r1), index(r2)
    rows = sorted(
        left.keys() & right.keys()
        if jointype == "inner"
        else left.keys() | right.keys()
        if jointype == "outer"
        else left
    )
    fields = [(k, np.promote_types(r1.dtype[k], r2.dtype[k])) for k in keys]
    mappings = []
    for r, other, suffix in ((r1, r2, r1postfix), (r2, r1, r2postfix)):
        mapping = {}
        for k in r.dtype.names:
            if k in keys:
                continue
            name = k + suffix if k in other.dtype.names else k
            mapping[k] = name
            fields.append((name, r.dtype[k]))
        mappings.append(mapping)
    out = np.empty(len(rows), fields)
    mask = np.ones(out.shape, np.ma.make_mask_descr(out.dtype))
    for k, t in fields:
        out[k] = (defaults or {}).get(k, np.ma.default_fill_value(t))
    for j, row in enumerate(rows):
        for k, v in zip(keys, row):
            out[k][j] = v
            mask[k][j] = False
        for r, idx, columns in zip((r1, r2), (left, right), mappings):
            if row in idx:
                for k, new in columns.items():
                    out[new][j] = r[k][idx[row]]
                    mask[new][j] = False
    return _wrap(out, usemask, asrecarray, mask)


def rec_join(
    key, r1, r2, jointype="inner", r1postfix="1", r2postfix="2", defaults=None
):
    return join_by(key, r1, r2, jointype, r1postfix, r2postfix, defaults, False, True)


# numpy/lib/recfunctions.py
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
