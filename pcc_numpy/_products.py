"""Strided tensor contractions with Python arithmetic and shared array storage."""

import operator

from ._array import asarray, ndarray
from ._axes import normalize_axis_index
from ._core.einsumfunc import (
    _parse_einsum_input,
    _parse_eq_to_batch_matmul,
    einsum_path,
)
from ._dtype import can_cast, result_type
from ._dtype import dtype as descriptor
from ._layout import offsets
from ._ops import matmul, multiply
from ._ufunc import finish


def _contiguous(a, fortran=False):
    if not a.size:
        return True
    step = a.itemsize
    axes = range(a.ndim) if fortran else reversed(range(a.ndim))
    for i in axes:
        if a.shape[i] > 1 and a.strides[i] != step:
            return False
        step *= a.shape[i]
    return True


def _layout(arrays, terms):
    """Collapse repeated axes, then broadcast matching labels across operands."""
    sizes = {}
    layouts = []
    for a, term in zip(arrays, terms, strict=True):
        if len(term) != a.ndim:
            raise ValueError("number of subscripts does not match operand rank")
        local = {}
        steps = {}
        for label, length, stride in zip(term, a.shape, a._strides, strict=True):
            if label in local and local[label] != length:
                raise ValueError(
                    f"dimensions for collapsing index {label!r} do not match ({local[label]} != {length})"
                )
            local[label] = length
            steps[label] = steps.get(label, 0) + stride
        for label, length in local.items():
            previous = sizes.get(label, 1)
            if previous == 1:
                sizes[label] = length
            elif length not in (1, previous):
                raise ValueError("operands could not be broadcast together")
            if length == 1:
                steps[label] = 0
        layouts.append(steps)
    return sizes, layouts


def _steps(layout, labels):
    return tuple(layout.get(label, 0) for label in labels)


def _keep_order(layouts, output, summed):
    """Resolve unit-stride axes first, retaining reduced axes as tie breakers."""
    # Two output labels may never occur together in one operand. The common
    # contraction label still orders them, as in ij,jk->ki.
    fastest = []
    for key in reversed(tuple(output) + tuple(sorted(summed))):
        dest = len(fastest)
        for i in range(len(fastest) - 1, -1, -1):
            other = fastest[i]
            comparisons = [
                abs(layout[key]) < abs(layout[other])
                for layout in layouts
                if layout.get(key) and layout.get(other)
            ]
            if comparisons:
                if not all(comparisons):
                    break
                dest = i
        fastest.insert(dest, key)
    return [output.index(key) for key in fastest if key in output]


def _allocate(shape, dt, order, arrays, layouts, output, summed):
    """Choose fastest-moving axes without changing the logical output order."""
    result = ndarray(shape, dt)
    if not result.size or len(shape) < 2 or order == "C":
        return result
    if order == "K":
        axes = _keep_order(layouts, output, summed)
    elif order == "F" or all(_contiguous(a, True) for a in arrays):
        axes = range(len(shape))
    else:
        return result
    strides = [0] * len(shape)
    step = 1
    for axis in axes:
        strides[axis] = step
        step *= shape[axis]
    result._strides = tuple(strides)
    return result


def _walk(layouts, labels, shape, starts):
    streams = [
        offsets(shape, _steps(layout, labels), start)
        for layout, start in zip(layouts, starts, strict=True)
    ]
    return zip(*streams, strict=True)


def _real_vector_data(a):
    if not a.dtype.isnative or a.dtype.char not in "fd" or a._storage.pitch != a.itemsize:
        return None
    if a._storage.typed is not None:
        return a._storage.typed
    if isinstance(a._storage.raw, list) or getattr(a._storage, "unbacked", False):
        return None
    raw = memoryview(a._storage.raw).cast("B")[a._storage.offset:]
    return raw[:len(raw) // a.itemsize * a.itemsize].cast(a.dtype.char)


def _real_dot_rows(a, b, result):
    """Walk the vector and each row using their individual element strides."""
    left, right = _real_vector_data(a), _real_vector_data(b)
    if left is None or right is None:
        return False
    from ._errors import report

    rows, depth = a.shape
    target = result._storage.typed
    vector = [right[b._offset + k * b._strides[0]] for k in range(depth)]
    row_step, step = a._strides
    flags = set()
    for i in range(rows):
        row = a._offset + i * row_step
        pos = row
        total = 0.0
        for value in vector:
            total += left[pos] * value
            pos += step
        if total != total:
            partial = 0.0
            for k, value in enumerate(vector):
                x = left[row + k * step]
                product = x * value
                updated = partial + product
                if (product != product and x == x and value == value) or (
                    partial == partial and product == product and updated != updated
                ):
                    flags.add("invalid")
                partial = updated
        target[i] = total
    if flags:
        report(flags, "dot")
    return True


def _contract(arrays, terms, output, dt, order="C", *, conjugate=False, einsum=False):
    """Multiply at each combined index and sum labels absent from the result."""
    if dt.kind not in "biufcO" and (einsum or dt.kind != "m"):
        raise TypeError("no product loop for this dtype")
    sizes, layouts = _layout(arrays, terms)
    summed = tuple(label for label in sizes if label not in output)
    shape = tuple(sizes[label] for label in output)
    reduced = tuple(sizes[label] for label in summed)
    result = _allocate(shape, dt, order, arrays, layouts, output, summed)
    if (not einsum and tuple(map(tuple, terms)) == ((0, 1), (1,))
        and dt.char in "fd" and result._storage.typed is not None
        and _real_dot_rows(*arrays, result)
    ):
        return result
    check_invalid = not einsum and dt.kind in "fc"
    invalid = False
    starts = _walk(layouts, output, shape, [a._offset for a in arrays])
    buffers = [a._storage for a in arrays]
    convert = [a.dtype != dt for a in arrays]
    # Use a fixed 16-byte group for contiguous real sums. In particular,
    # alternating double values accumulate independently before the final add.
    lanes = 1
    if (
        einsum
        and len(arrays) <= 2
        and dt.kind == "f"
        and dt.itemsize in (4, 8)
        and len(summed) == 1
        and all(layout.get(summed[0]) == 1 for layout in layouts)
    ):
        lanes = 16 // dt.itemsize
    narrow = (dt.kind == "c" and dt.itemsize == 8) or (
        einsum and dt.kind == "f" and dt.itemsize == 4
    )
    # NumPy limits the inner reduction to the current iterator buffer size.
    # Keep this boundary for broadcast inputs too, where a single unbounded
    # running sum would lose low bits even though no buffer needs copying.
    chunk_size = 0
    if einsum and dt.kind in "fc":
        from ._configuration import getbufsize

        chunk_size = getbufsize()

    def merge(totals):
        while len(totals) > 1:
            totals = [
                dt.convert(totals[k] + totals[k + 1], casting=True)
                for k in range(0, len(totals), 2)
            ]
        return totals[0]

    for dest, origin in zip(offsets(shape, result._strides, 0), starts, strict=True):
        partial = None
        totals = [0] * lanes
        positions_for_sum = _walk(layouts, summed, reduced, origin)
        for index, positions in enumerate(positions_for_sum):
            if chunk_size and index and index % chunk_size == 0:
                block = merge(totals)
                partial = (
                    block
                    if partial is None
                    else dt.convert(partial + block, casting=True)
                )
                totals = [0] * lanes
            for i, pos in enumerate(positions):
                value = buffers[i][pos]
                if convert[i]:
                    value = dt.convert(value, casting=True)
                if i == 0:
                    product = (
                        value.conjugate() if conjugate and dt.kind in "cO" else value
                    )
                else:
                    factor = product
                    product = product * value
                    if check_invalid and product != product and factor == factor and value == value:
                        invalid = True
                    if narrow:
                        product = dt.convert(product, casting=True)
            lane = index % lanes
            if index == 0 and (not einsum or dt.kind == "O"):
                total = product
            else:
                total = totals[lane] + product
                if check_invalid and total != total and product == product and totals[lane] == totals[lane]:
                    invalid = True
            totals[lane] = dt.convert(total, casting=True) if narrow else total
        final = merge(totals)
        result._storage[dest] = dt.convert(
            final if partial is None else partial + final, casting=True
        )
    if invalid:
        from ._errors import report

        report({"invalid"}, "dot")
    return result


def _output(out):
    if out is not None:
        if not isinstance(out, ndarray):
            raise TypeError("out must be an array")
        if out._storage.readonly:
            raise ValueError("output is read-only")


def _pair(a, b, axis, out=None, conjugate=False):
    a, b = asarray(a), asarray(b)
    _output(out)
    left = tuple(range(a.ndim))
    right = list(range(a.ndim, a.ndim + b.ndim))
    if a.ndim and b.ndim:
        if a.shape[-1] != b.shape[axis]:
            raise ValueError("shapes are not aligned")
        right[axis] = left[-1]
        output = left[:-1] + tuple(k for k in right if k != left[-1])
    else:
        output = left + tuple(right)
    dt = result_type(a, b)
    if out is not None and (out.dtype != dt or not _contiguous(out)):
        raise ValueError("dot requires a C-contiguous output of the result dtype")
    result = _contract((a, b), (left, right), output, dt, conjugate=conjugate)
    if out is not None:
        finish(result, out)
        result = out
    return finish(result)


def dot(a, b, out=None):
    """Contract the last axis of a with the second-to-last axis of b."""
    b = asarray(b)
    return _pair(a, b, -2 if b.ndim > 1 else -1, out)


def inner(a, b, /):
    """Contract the final axes without complex conjugation."""
    return _pair(a, b, -1)


def vdot(a, b, /):
    """Flatten in C order and conjugate the first vector."""
    return _pair(asarray(a).ravel(), asarray(b).ravel(), -1, conjugate=True)


def _einsum_step(arrays, terms, output, dtype, order, casting, out):
    if len(arrays) == 1 and out is None and set(terms[0]) == set(output):
        # A permutation or diagonal is a writable view, including negative steps.
        a = arrays[0]
        sizes, _ = _layout(arrays, terms)
        shape = tuple(sizes[k] for k in output)
        steps = tuple(
            sum(step for label, step in zip(terms[0], a._strides) if label == k)
            for k in output
        )
        return a._view(shape, steps, a._offset)
    operands = arrays if out is None else [*arrays, out]
    dt = result_type(*operands) if dtype is None else descriptor(dtype)
    if not all(can_cast(a, dt, casting) for a in operands):
        raise TypeError("input cannot be cast to the requested einsum dtype")
    if out is not None and not can_cast(dt, out.dtype, casting):
        raise TypeError("einsum result cannot be cast to the output dtype")
    return _contract(arrays, terms, output, dt, order, einsum=True)


# Adapted from NumPy 2.4.4, numpy/_core/einsumfunc.py. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
def bmm_einsum(eq, a, b, out=None, *, dtype, casting, order):
    """Fuse contracted labels and run a Python matrix or broadcast product."""
    left, right, shape_a, shape_b, shape_ab, perm, elementwise = (
        _parse_eq_to_batch_matmul(eq, a.shape, b.shape)
    )
    if order == "A":
        order = "F" if _contiguous(a, True) and _contiguous(b, True) else "C"
    if left is not None:
        a = asarray(einsum(left, a))
    if right is not None:
        b = asarray(einsum(right, b))
    if shape_a is not None:
        a = a.reshape(shape_a)
    if shape_b is not None:
        b = b.reshape(shape_b)
    operation = multiply if elementwise else matmul
    result = operation(a, b, dtype=dtype, casting=casting)
    if shape_ab is not None:
        result = result.reshape(shape_ab)
    if perm is not None:
        result = result.transpose(perm)
    if out is not None:
        if not can_cast(result.dtype, out.dtype, casting):
            raise TypeError("einsum result cannot be cast to the output dtype")
        return finish(asarray(result), out)
    if result.ndim > 1:
        if order == "C" and not _contiguous(result):
            return result.copy()
        if order == "F" and not _contiguous(result, True):
            return result.T.copy().T
    return result


def einsum(*operands, out=None, optimize=False, **kwargs):
    """Execute Einstein summation in one pass or in the order from einsum_path."""
    _output(out)
    unexpected = set(kwargs) - {"casting", "dtype", "order"}
    if unexpected:
        raise TypeError(f"unexpected einsum options {sorted(unexpected)}")
    dtype = kwargs.get("dtype")
    order = kwargs.get("order", "K")
    casting = kwargs.get("casting", "safe")
    if order is not None and not isinstance(order, str):
        raise TypeError("order must be a string")
    order = "K" if order is None else order.upper()
    if order not in ("C", "F", "A", "K"):
        raise ValueError("invalid einsum order")
    if casting not in ("no", "equiv", "safe", "same_kind", "unsafe"):
        raise ValueError("invalid einsum casting rule")
    if dtype is not None:
        dtype = descriptor(dtype)
    if optimize is False:
        inputs, output, arrays = _parse_einsum_input(operands, direct=True)
        terms = inputs.split(",")
        result = _einsum_step(arrays, terms, output, dtype, order, casting, out)
        return finish(result, out)

    arrays, path = einsum_path(*operands, optimize=optimize, einsum_call=True)
    for i, (positions, expression, _) in enumerate(path):
        selected = [arrays.pop(pos) for pos in positions]
        target = out if i == len(path) - 1 else None
        if len(selected) == 2:
            # Optimized pairs use the ufunc casting default.
            result = bmm_einsum(
                expression,
                *selected,
                out=target,
                dtype=dtype,
                casting=kwargs.get("casting", "same_kind"),
                order=order,
            )
        else:
            result = einsum(
                expression,
                *selected,
                out=target,
                dtype=dtype,
                casting=casting,
                order=order,
            )
        arrays.append(result)
    return arrays[0]


def diagonal(a, offset=0, axis1=0, axis2=1):
    """Return a read-only view with the selected diagonal on the final axis."""
    a = asarray(a)
    if a.ndim < 2:
        raise ValueError("diag requires an array of at least two dimensions")
    i = normalize_axis_index(axis1, a.ndim)
    j = normalize_axis_index(axis2, a.ndim)
    if i == j:
        raise ValueError("axis1 and axis2 cannot be the same")
    offset = operator.index(offset)
    row, col = max(0, -offset), max(0, offset)
    length = max(0, min(a.shape[i] - row, a.shape[j] - col))
    keep = tuple(k for k in range(a.ndim) if k not in (i, j))
    steps = a._strides
    base = a._offset + row * steps[i] + col * steps[j] if length else a._offset
    view = a._view(
        tuple(a.shape[k] for k in keep) + (length,),
        tuple(steps[k] for k in keep) + (steps[i] + steps[j],),
        base,
    )
    view._storage = view._storage.toreadonly()
    return view


def trace(a, offset=0, axis1=0, axis2=1, dtype=None, out=None):
    """Reduce the selected diagonal using sum's accumulator dtype."""
    return diagonal(a, offset, axis1, axis2).sum(axis=-1, dtype=dtype, out=out)
