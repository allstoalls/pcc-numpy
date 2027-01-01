# Adapted from NumPy 2.4.4, numpy/lib/_function_base_impl.py. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Strided, broadcast and nested iteration with Python-owned views."""

import operator
import re
from ._array import asarray, ndarray
from ._axes import normalize_axis_index
from ._dtype import can_cast, dtype, result_type
from ._layout import size_of, broadcast_strides, c_strides
from ._selection import broadcast_shapes, broadcast_to
from ._indexing import ndindex
from ._sorting import _merge


class broadcast:
    __slots__ = ("index", "iters", "nd", "ndim", "numiter", "shape", "size", "_views")

    def __init__(self, *args):
        if len(args) > 64:
            raise ValueError("too many operands")
        arrays = [asarray(a) for a in args]
        self.shape = broadcast_shapes(*(a.shape for a in arrays))
        self.ndim = self.nd = len(self.shape)
        self.size = size_of(self.shape)
        self.numiter = len(args)
        self._views = [broadcast_to(a, self.shape) for a in arrays]
        self.reset()

    def reset(self):
        self.index = 0
        self.iters = tuple(a.flat for a in self._views)

    def __iter__(self):
        return self

    def __next__(self):
        if self.index >= self.size:
            raise StopIteration
        self.index += 1
        return tuple(next(it) for it in self.iters)


def _view(a, shape, steps, pos, write):
    view = a._view(shape, steps, pos)
    if not write:
        view._storage = a._storage.toreadonly()
    return view


class nditer:
    """Expose scalar views or contiguous runs while advancing the index."""

    __slots__ = (
        "dtypes",
        "has_index",
        "has_multi_index",
        "itersize",
        "ndim",
        "nop",
        "operands",
        "__dict__",
    )

    @property
    def has_delayed_bufalloc(self):
        return self._delayed

    @property
    def iterationneedsapi(self):
        return any(t.hasobject for t in self.dtypes)

    def copy(self):
        import copy

        result = copy.copy(self)
        result._children = []
        result._flags = self._flags.copy()
        result._writeback = []
        return result

    def debug_print(self):
        print("nditer", self.iterindex, self.shape, self.dtypes, self._steps)

    def remove_multi_index(self):
        self._flags.discard("multi_index")
        self.has_multi_index = False
        self.reset()

    def remove_axis(self, i):
        k = normalize_axis_index(i, self.ndim)
        self._shape = self._shape[:k] + self._shape[k + 1 :]
        self._steps = [s[:k] + s[k + 1 :] for s in self._steps]
        self._axes = [x - (x > k) for x in self._axes if x != k]
        self._reverse = {x - (x > k) for x in self._reverse if x != k}
        self.ndim -= 1
        self.itersize = size_of(self._shape)
        self._range = (0, self.itersize)
        self._configure_runs(self._buffer_size)
        self.reset()

    def enable_external_loop(self):
        if self.has_index or self.has_multi_index:
            raise ValueError("remove index tracking before enabling external loops")
        self._external = True
        self._flags.add("external_loop")
        self._configure_runs(self._buffer_size)
        self.reset()

    def __init__(
        self,
        op,
        flags=None,
        op_flags=None,
        op_dtypes=None,
        order="K",
        casting="safe",
        op_axes=None,
        itershape=None,
        buffersize=0,
    ):
        values = list(op) if isinstance(op, (tuple, list)) else [op]
        self._flags = set(flags or ())
        if not values:
            raise ValueError("at least one operand is required")
        if self._flags - {
            "buffered",
            "c_index",
            "f_index",
            "multi_index",
            "external_loop",
            "zerosize_ok",
            "refs_ok",
            "common_dtype",
            "copy_if_overlap",
            "delay_bufalloc",
            "grow_inner",
            "ranged",
            "reduce_ok",
        }:
            raise ValueError("invalid iterator flag")
        self.has_index = bool(self._flags & {"c_index", "f_index"})
        self.has_multi_index = "multi_index" in self._flags
        self._external = "external_loop" in self._flags
        if self._external and (self.has_index or self.has_multi_index):
            raise ValueError("external loops cannot track individual indices")
        if {"c_index", "f_index"} <= self._flags:
            raise ValueError("only one index order can be tracked")
        if order not in "CFKA":
            raise ValueError("unknown iteration order")
        self.nop = len(values)
        if not op_flags:
            op_flags = [
                ["writeonly", "allocate"] if x is None else ["readonly"] for x in values
            ]
        elif isinstance(op_flags[0], str):
            op_flags = [op_flags] * len(values)
        if len(op_flags) != self.nop:
            raise ValueError("one flag list per operand is required")
        self._write = [bool({"writeonly", "readwrite"} & set(f)) for f in op_flags]
        arrays = [None if a is None else asarray(a) for a in values]
        if op_axes is not None:
            for i, (a, axes) in enumerate(zip(arrays, op_axes, strict=True)):
                if a is None or axes is None:
                    continue
                actual = [k for k in axes if k >= 0]
                if len(set(actual)) != a.ndim or len(actual) != a.ndim:
                    raise ValueError("each operand axis must occur once")
                arrays[i] = a._view(
                    tuple(a.shape[k] if k >= 0 else 1 for k in axes),
                    tuple(a._strides[k] if k >= 0 else 0 for k in axes),
                    a._offset,
                )
        shape = broadcast_shapes(*(a.shape for a in arrays if a is not None))
        if itershape is not None:
            implied = (1,) * (len(itershape) - len(shape)) + shape
            shape = broadcast_shapes(
                shape,
                tuple(implied[i] if n == -1 else n for i, n in enumerate(itershape)),
            )
        self._shape = shape
        self.ndim = len(shape)
        self.itersize = size_of(shape)
        if not self.itersize and "zerosize_ok" not in self._flags:
            raise ValueError("iteration of zero-sized operands is not enabled")
        if not isinstance(op_dtypes, (list, tuple)):
            op_dtypes = [op_dtypes] * len(arrays)
        common = result_type(*(a for a in arrays if a is not None))
        self._writeback = []
        for i, (a, spec, write, f) in enumerate(
            zip(arrays, op_dtypes, self._write, op_flags, strict=True)
        ):
            dt = (
                dtype(spec)
                if spec is not None
                else common
                if a is None or "common_dtype" in self._flags
                else a.dtype
            )
            if dt.hasobject and "refs_ok" not in self._flags:
                raise TypeError("object operands require refs_ok")
            if a is None:
                if "allocate" not in f:
                    raise ValueError("missing operand requires allocate")
                arrays[i] = ndarray(shape, dt)
                if "no_subtype" not in f:
                    candidates = [
                        v
                        for v in values
                        if isinstance(v, ndarray) and type(v) is not ndarray
                    ]
                    if candidates:
                        owner = max(
                            candidates,
                            key=lambda a: getattr(a, "__array_priority__", 0),
                        )
                        try:
                            arrays[i] = owner.__array_wrap__(arrays[i])
                        except ValueError as e:
                            raise RuntimeError(
                                "cannot allocate output with the input subtype"
                            ) from e
                continue
            if write and a._storage.readonly:
                raise ValueError("operand is read-only")
            if shape != a.shape and (
                "no_broadcast" in f or write and "reduce_ok" not in self._flags
            ):
                raise ValueError("output operands cannot broadcast")
            if dt != a.dtype:
                if "buffered" not in self._flags and not {"copy", "updateifcopy"} & set(
                    f
                ):
                    raise TypeError("conversion requires copying or buffering")
                if (
                    not can_cast(a, dt, casting)
                    or write
                    and not can_cast(dt, a.dtype, casting)
                ):
                    raise TypeError("invalid iterator cast")
                arrays[i] = a.astype(dt, casting=casting)
                if write:
                    self._writeback.append((a, arrays[i]))
            elif (
                "copy_if_overlap" in self._flags
                and not write
                and any(
                    w and b is not None and a._storage.raw is b._storage.raw
                    for b, w in zip(arrays, self._write, strict=True)
                )
            ):
                arrays[i] = a.copy()
        self.operands = tuple(arrays)
        self.dtypes = tuple(a.dtype for a in arrays)
        self._steps = [broadcast_strides(a.shape, a._strides, shape) for a in arrays]
        self._axes = list(range(self.ndim))
        self._reverse = set()
        if order == "F" or order == "A" and all(a.flags.f_contiguous for a in arrays):
            self._axes.reverse()
        elif order == "K":
            self._axes = _merge(
                [-max(abs(s[k]) for s in self._steps) for k in self._axes]
            )
            self._reverse = {
                k
                for k in self._axes
                if all(s[k] <= 0 for s in self._steps)
                and any(s[k] for s in self._steps)
            }
        # Merge axes only when every operand keeps a constant step through
        # the boundary. A short buffer must not straddle a gap in a view.
        self._buffer_size = buffersize
        self._configure_runs(buffersize)
        self._range = (0, self.itersize)
        self._children = []
        self.reset()
        self._delayed = "delay_bufalloc" in self._flags

    def _configure_runs(self, buffersize):
        shape = self._shape
        self._run = 1
        self._inner = [1] * self.nop
        if self._external:
            for k in reversed(self._axes):
                if shape[k] <= 1:
                    continue
                strides = [-s[k] if k in self._reverse else s[k] for s in self._steps]
                if self._run == 1:
                    self._inner = strides
                elif any(
                    s != step * self._run for s, step in zip(strides, self._inner)
                ):
                    break
                self._run *= shape[k]
        if buffersize < 0:
            raise ValueError("negative buffer size")
        self._limit = buffersize or self._run

    @property
    def shape(self):
        return (
            self._shape
            if self.has_multi_index
            else tuple(self._shape[i] for i in reversed(self._axes))
        )

    @property
    def finished(self):
        return self._pos >= self._range[1]

    @property
    def iterindex(self):
        return self._pos

    @iterindex.setter
    def iterindex(self, n):
        if not self._range[0] <= n < self._range[1]:
            raise IndexError("iterator index out of bounds")
        self._pos = n
        self._started = False

    @property
    def iterrange(self):
        return self._range

    @iterrange.setter
    def iterrange(self, limits):
        start, end = limits
        if not 0 <= start <= end <= self.itersize:
            raise ValueError("invalid iterator range")
        self._range = (start, end)
        self.reset()

    def _coords(self):
        if self._delayed:
            raise ValueError("iterator requires reset before first use")
        if self.finished:
            raise ValueError("iterator is past the end")
        coords = [0] * self.ndim
        p = self._pos
        for k in reversed(self._axes):
            p, r = divmod(p, self._shape[k])
            coords[k] = self._shape[k] - 1 - r if k in self._reverse else r
        return tuple(coords)

    @property
    def multi_index(self):
        if not self.has_multi_index:
            raise ValueError("multi-index tracking is disabled")
        return self._coords()

    @multi_index.setter
    def multi_index(self, coords):
        pos = 0
        if len(coords) != self.ndim:
            raise ValueError("incorrect index rank")
        for k in self._axes:
            v = operator.index(coords[k])
            if not 0 <= v < self._shape[k]:
                raise IndexError("index out of bounds")
            pos = pos * self._shape[k] + (
                self._shape[k] - 1 - v if k in self._reverse else v
            )
        self.iterindex = pos

    @property
    def index(self):
        if not self.has_index:
            raise ValueError("index tracking is disabled")
        coord = self._coords()
        return (
            sum(x * s for x, s in zip(coord, c_strides(self._shape)))
            if "c_index" in self._flags
            else sum(x * s for x, s in zip(coord[::-1], c_strides(self._shape[::-1])))
        )

    @property
    def _chunk(self):
        return min(
            self._limit, self._run - self._pos % self._run, self._range[1] - self._pos
        )

    @property
    def value(self):
        coord = self._coords()
        results = []
        for a, steps, write, step in zip(
            self.operands, self._steps, self._write, self._inner, strict=True
        ):
            pos = a._offset + sum(i * s for i, s in zip(coord, steps))
            if self._external:
                v = _view(a, (self._chunk,), (step,), pos, write)
            else:
                v = _view(a, (), (), pos, write)
            results.append(v)
        return results[0] if self.nop == 1 else tuple(results)

    @property
    def itviews(self):
        return tuple(
            _view(a, self._shape, s, a._offset, w)
            for a, s, w in zip(self.operands, self._steps, self._write)
        )

    def __iter__(self):
        return self

    def __len__(self):
        return self.nop

    def __getitem__(self, i):
        values = self.value
        return (values,)[i] if self.nop == 1 else values[i]

    def __setitem__(self, i, x):
        self[i][...] = x

    def reset(self):
        self._delayed = False
        self._pos = self._range[0]
        self._started = False
        self._sync()

    def _sync(self):
        if self._children and not self.finished:
            child, axes = self._children[0]
            for dest, source, steps in zip(child.operands, self.operands, self._steps):
                dest._offset = source._offset + sum(
                    i * s for i, s in zip(self._coords(), steps)
                )
            child.reset()

    def iternext(self):
        self._pos += self._chunk
        self._sync()
        return not self.finished

    def __next__(self):
        if self._started:
            self.iternext()
        if self.finished:
            raise StopIteration
        self._started = True
        return self.value

    def close(self):
        for original, temporary in self._writeback:
            original[...] = temporary
        self._writeback.clear()
        self._pos = self._range[1]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def nested_iters(
    op,
    axes,
    flags=None,
    op_flags=None,
    op_dtypes=None,
    order="K",
    casting="safe",
    buffersize=0,
):
    from ._selection import broadcast_arrays

    arrays = broadcast_arrays(*(op if isinstance(op, (tuple, list)) else [op]))
    dims = arrays[0].ndim
    groups = [tuple(normalize_axis_index(k, dims) for k in group) for group in axes]
    if len(groups) < 2 or len({k for g in groups for k in g}) != sum(map(len, groups)):
        raise ValueError("expected distinct groups of axes")
    iterators = []
    for group in groups:
        views = [
            a._view(
                tuple(a.shape[k] for k in group),
                tuple(a._strides[k] for k in group),
                a._offset,
            )
            for a in arrays
        ]
        iterator = nditer(
            views, flags, op_flags, op_dtypes, order, casting, buffersize=buffersize
        )
        if iterators:
            iterators[-1]._children.append((iterator, group))
        iterators.append(iterator)
    iterators[0].reset()
    return tuple(iterators)


class vectorize:
    """Call a Python function on broadcast scalars or generalized core dimensions."""

    def __init__(
        self,
        pyfunc=None,
        otypes=None,
        doc=None,
        excluded=None,
        cache=False,
        signature=None,
    ):
        self.pyfunc = pyfunc
        self.otypes = otypes
        self.excluded = set(excluded or ())
        self.cache = cache
        self.signature = signature
        self.__doc__ = doc or getattr(pyfunc, "__doc__", None)
        self.__name__ = getattr(pyfunc, "__name__", "vectorize")

    def __call__(self, *args, **kwargs):
        if self.pyfunc is None:
            return vectorize(
                args[0],
                self.otypes,
                self.__doc__,
                self.excluded,
                self.cache,
                self.signature,
            )
        items = [(i, x) for i, x in enumerate(args) if i not in self.excluded]
        items.extend((k, x) for k, x in kwargs.items() if k not in self.excluded)
        if not items:
            return self.pyfunc(*args, **kwargs)
        arrays = [asarray(x) for _, x in items]
        if self.signature is not None:

            def groups(part):
                return [
                    tuple(g.split(",")) if g else ()
                    for g in re.findall(r"\(([^()]*)\)", part.replace(" ", ""))
                ]

            left, right = map(groups, self.signature.split("->"))
            if len(left) != len(arrays) or not right:
                raise ValueError("invalid vectorize signature")
        else:
            left = [()] * len(arrays)
            right = None
        sizes = {}

        def check(term, shape):
            if len(term) != len(shape):
                raise ValueError("incorrect core rank")
            for label, n in zip(term, shape):
                if sizes.setdefault(label, n) != n:
                    raise ValueError("inconsistent core dimension")

        outer = ()
        for a, term in zip(arrays, left):
            split = a.ndim - len(term)
            check(term, a.shape[split:])
            outer = broadcast_shapes(outer, a.shape[:split])
        views = [
            broadcast_to(a, outer + tuple(sizes[k] for k in term))
            for a, term in zip(arrays, left)
        ]
        outputs = None
        for index in ndindex(outer):
            positional, keywords = list(args), dict(kwargs)
            for (name, _), view in zip(items, views):
                value = view[index]
                if isinstance(name, int):
                    positional[name] = value
                else:
                    keywords[name] = value
            values = self.pyfunc(*positional, **keywords)
            if not isinstance(values, tuple):
                values = (values,)
            if outputs is None:
                if right is None:
                    right = [()] * len(values)
                if len(right) != len(values):
                    raise ValueError("wrong number of outputs")
                for term, value in zip(right, values):
                    check(term, asarray(value).shape)
                dtypes = (
                    self.otypes
                    if self.otypes is not None
                    else [asarray(x).dtype for x in values]
                )
                outputs = [
                    ndarray(outer + tuple(sizes[k] for k in term), dt)
                    for term, dt in zip(right, dtypes, strict=True)
                ]
            for out, value in zip(outputs, values, strict=True):
                out[index] = value
        if outputs is None:
            if self.otypes is None:
                raise ValueError("empty inputs require otypes")
            outputs = [
                ndarray(outer + tuple(sizes[k] for k in term), dt)
                for term, dt in zip(
                    right or [()] * len(self.otypes), self.otypes, strict=True
                )
            ]
        return outputs[0] if len(outputs) == 1 else tuple(outputs)
