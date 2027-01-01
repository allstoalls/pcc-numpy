"""Broadcast array indices over the storage of a possibly strided view."""

import operator

from ._layout import (
    broadcast_shape,
    broadcast_strides,
    compact_strides,
    check_size,
    index_layout,
    offsets,
)
from ._scalars import bool_, generic


def _parts(key):
    return key if isinstance(key, tuple) else (key,)


def is_advanced(key):
    from ._array import ndarray

    return any(
        isinstance(k, (bool, bool_, ndarray, list, tuple, range, memoryview))
        or not isinstance(k, generic)
        and not hasattr(k, "__index__")
        and hasattr(k, "__array__")
        for k in _parts(key)
    )


def _index(k):
    from ._array import asarray, ndarray

    if (
        isinstance(k, (bool, bool_, ndarray, list, tuple, range, memoryview))
        or not isinstance(k, generic)
        and not hasattr(k, "__index__")
        and hasattr(k, "__array__")
    ):
        x = asarray(k.tolist() if isinstance(k, memoryview) else k)
        if not x.size and not isinstance(k, ndarray):
            x = x.astype(int)
        if x.dtype.kind not in "biu":
            raise IndexError(
                "arrays used as indices must be of integer or boolean type"
            )
        return x
    if k is None or k is Ellipsis or isinstance(k, slice):
        return k
    try:
        return operator.index(k)
    except TypeError:
        raise IndexError("invalid array index") from None


def coordinates(mask):
    from ._array import asarray
    from ._indexing import ndindex

    values = []
    for coord, pos in zip(
        ndindex(mask.shape),
        offsets(mask.shape, mask._strides, mask._offset),
        strict=True,
    ):
        if mask._storage[pos]:
            values.extend(coord)
    data = asarray(values, int)
    length = len(values) // mask.ndim
    return tuple(data._view((length,), (mask.ndim,), i) for i in range(mask.ndim))


def _deltas(indices, shape):
    """Validate and snapshot indices before a write can change their source."""
    streams = []
    for x, _, _ in indices:
        steps = broadcast_strides(x.shape, x._strides, shape)
        streams.append(offsets(shape, steps, x._offset))
    for positions in zip(*streams, strict=True):
        delta = 0
        for (x, length, stride), pos in zip(indices, positions, strict=True):
            index = x._storage[pos]
            if not -length <= index < length:
                raise IndexError(
                    f"index {index} is out of bounds for axis of size {length}"
                )
            delta += (index % length) * stride
        yield delta


class Selection:
    """A broadcast block of index offsets interleaved with basic slice axes."""

    def __init__(self, a, key):
        from ._array import asarray, ndarray

        parts = [_index(k) for k in _parts(key)]
        self.fortran = False
        self.full_mask = False
        self.scalar = False
        if len(parts) == 1 and isinstance(parts[0], ndarray):
            mask = parts[0]
            if mask.dtype.kind == "b" and mask.ndim and mask.shape == a.shape:
                self.full_mask = True
                self.deltas = [
                    dest
                    for dest, src in zip(
                        offsets(a.shape, a._strides, a._offset),
                        offsets(mask.shape, mask._strides, mask._offset),
                        strict=True,
                    )
                    if mask._storage[src]
                ]
                self.start = 0
                self.basic_shape = self.basic_steps = ()
                self.insert = 0
                self.shape = self.index_shape = (len(self.deltas),)
                return

        consumed = 0
        ellipsis = False
        for k in parts:
            if k is Ellipsis:
                if ellipsis:
                    raise IndexError("only one ellipsis is allowed")
                ellipsis = True
            elif k is not None:
                consumed += (
                    k.ndim if isinstance(k, ndarray) and k.dtype.kind == "b" else 1
                )
        if consumed > a.ndim:
            raise IndexError(
                f"too many indices for array: array is {a.ndim}-dimensional, but {consumed} were indexed"
            )

        axis = retained = groups = 0
        in_group = False
        self.insert = 0
        basic = []
        removed = set()
        indices = []
        for k in parts:
            if k is None or k is Ellipsis or isinstance(k, slice):
                in_group = False
                if k is Ellipsis:
                    count = a.ndim - consumed
                    basic.extend([slice(None)] * count)
                    retained += count
                    axis += count
                else:
                    basic.append(k)
                    retained += 1
                    if k is not None:
                        axis += 1
                continue
            # Scalar integers participate in grouping. An ellipsis always
            # separates groups, including when it consumes no axes.
            if not in_group:
                groups += 1
                self.insert = retained if groups == 1 else 0
                in_group = True
            if not isinstance(k, ndarray):
                basic.append(k)
                axis += 1
                continue
            if k.dtype.kind == "b":
                if k.ndim == 0:
                    indices.append((asarray([0] if bool(k) else [], int), 1, 0))
                    continue
                for i, n in enumerate(k.shape):
                    if n and n != a.shape[axis + i]:
                        raise IndexError(
                            f"boolean index did not match indexed array along axis {axis + i}; size of axis is {a.shape[axis + i]} but size of corresponding boolean axis is {n}"
                        )
                columns = coordinates(k)
            else:
                columns = (k,)
            for column in columns:
                indices.append((column, a.shape[axis], a._strides[axis]))
                removed.add(retained + len(removed))
                basic.append(slice(None))
                axis += 1

        shape, steps, self.start, _ = index_layout(
            a.shape, a._strides, a._offset, tuple(basic)
        )
        self.basic_shape = tuple(n for i, n in enumerate(shape) if i not in removed)
        self.basic_steps = tuple(n for i, n in enumerate(steps) if i not in removed)
        if len(indices) >= 64:
            raise IndexError("too many advanced indices")
        if len(indices) == 1:
            block = indices[0][0]
            self.fortran = block.flags.f_contiguous and not block.flags.c_contiguous
        self.index_shape = ()
        for x, _, _ in indices:
            try:
                self.index_shape = broadcast_shape(self.index_shape, x.shape)
            except ValueError:
                raise IndexError(
                    "indexing arrays could not be broadcast together"
                ) from None
        i = self.insert
        self.shape = self.basic_shape[:i] + self.index_shape + self.basic_shape[i:]
        check_size(self.shape, a.itemsize)
        self.scalar = not self.shape and not ellipsis
        self.deltas = list(_deltas(indices, self.index_shape))

    def positions(self):
        """Addresses in result order, including repetitions."""
        i = self.insert
        for prefix in offsets(self.basic_shape[:i], self.basic_steps[:i], self.start):
            for delta in self.deltas:
                yield from offsets(
                    self.basic_shape[i:], self.basic_steps[i:], prefix + delta
                )

    def gather(self, a):
        from ._array import ndarray

        if self.scalar:
            return a._scalar(self.start + self.deltas[0])
        # Materialize the selected subarrays together. Move only the axes
        # of this independent allocation when the index block is internal.
        result = ndarray(
            self.index_shape + self.basic_shape,
            a.dtype,
            order="F" if self.fortran and not self.basic_shape else "C",
        )
        if result.size and self.basic_shape:
            result._strides = result._strides[
                : len(self.index_shape)
            ] + compact_strides(self.basic_shape, self.basic_steps)
        dest = offsets(result.shape, result._strides, 0)
        for delta in self.deltas:
            for pos in offsets(self.basic_shape, self.basic_steps, self.start + delta):
                result._storage[next(dest)] = a._storage[pos]
        i = self.insert
        n = len(self.index_shape)
        if i and n:
            order = (
                tuple(range(n, n + i))
                + tuple(range(n))
                + tuple(range(n + i, result.ndim))
            )
            return result.transpose(order)
        return result


def indexed_positions(a, key):
    if is_advanced(key):
        plan = Selection(a, key)
        return plan.shape, plan.positions()
    shape, steps, start, _ = index_layout(a.shape, a._strides, a._offset, key)
    return shape, offsets(shape, steps, start)
