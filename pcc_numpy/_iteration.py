# Adapted from NumPy 2.4.4, numpy/lib/_function_base_impl.py. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Strided, broadcast and nested iteration with Python-owned views."""

import operator
import re
import builtins
import sys
from ._ufunc import frompyfunc

np = sys.modules[__package__]
from ._array import asarray, ndarray
from ._axes import normalize_axis_index
from ._dtype import can_cast, dtype, result_type
from ._layout import size_of, broadcast_strides, c_strides
from ._selection import broadcast_shapes
from ._layout import elementwise_strides
from ._ops import BUFSIZE


class broadcast:
    __slots__ = ("index", "iters", "nd", "ndim", "numiter", "shape", "size")

    def __init__(self, *arrays, **kwargs):
        if kwargs:
            raise ValueError("broadcast does not accept keyword arguments")
        inputs = []
        for a in arrays:
            if isinstance(a, broadcast):
                inputs.extend(it.base for it in a.iters)
            else:
                inputs.append(asarray(a))
        if len(inputs) > 64:
            raise ValueError("too many operands")
        try:
            self.shape = broadcast_shapes(*(a.shape for a in inputs))
        except ValueError:
            for j, b in enumerate(inputs):
                for i, a in enumerate(inputs[:j]):
                    try:
                        broadcast_shapes(a.shape, b.shape)
                    except ValueError:
                        raise ValueError(
                            f"shape mismatch between arg {i} with shape {a.shape} and arg {j} with shape {b.shape}"
                        ) from None
            raise
        self.ndim = self.nd = len(self.shape)
        self.size = size_of(self.shape)
        self.numiter = len(inputs)
        # Iterators retain the input as their base while indexing the full
        # broadcast shape. Repeated positions map back to the source storage.
        self.iters = tuple(a.flat for a in inputs)
        for it, a in zip(self.iters, inputs, strict=True):
            it._view = a._view(
                self.shape,
                broadcast_strides(a.shape, a._strides, self.shape),
                a._offset,
            )
        self.reset()

    __init__.__text_signature__ = "(self, /, *arrays)"

    def reset(self, /):
        self.index = 0
        for it in self.iters:
            it._reset()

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


_access_flags = {"readwrite", "writeonly", "readonly"}
_operand_options = _access_flags | {
    "allocate",
    "arraymask",
    "writemasked",
    "aligned",
    "contig",
    "nbo",
    "copy",
    "updateifcopy",
    "no_broadcast",
    "no_subtype",
    "overlap_assume_elementwise",
}


def _operand_flags(values, options):
    if not options:
        options = [
            ("writeonly", "allocate") if a is None else ("readonly",) for a in values
        ]
    elif isinstance(options[0], str):
        options = [options] * len(values)
    if len(options) != len(values):
        raise ValueError("one flag list per operand is required")
    flags = [frozenset(f) for f in options]
    for a, f in zip(values, flags):
        if f - _operand_options or len(f & _access_flags) != 1:
            raise ValueError("invalid iterator operand flags")
        if a is None and ("allocate" not in f or "readonly" in f):
            raise ValueError("a missing operand must be allocated and writable")
        if "readonly" not in f and a is not None:
            if not isinstance(a, ndarray):
                raise TypeError("writable operands must be arrays")
            if a._storage.readonly:
                raise ValueError("operand is read-only")
        if "writemasked" in f and f & {"arraymask", "readonly"}:
            raise ValueError("a masked operand must be a writable non-mask array")
    if sum("arraymask" in f for f in flags) != int(
        any("writemasked" in f for f in flags)
    ):
        raise ValueError("masked writes require exactly one array mask")
    return flags


def _operand_types(arrays, specs, flags, common):
    # A list can describe either the operands or the fields of one record.
    if isinstance(specs, (tuple, list)) and len(specs) == len(arrays):
        try:
            types = [None if t is None else dtype(t) for t in specs]
        except (TypeError, ValueError):
            types = [dtype(specs)] * len(arrays)
    else:
        types = [None if specs is None else dtype(specs)] * len(arrays)
    types = [
        t
        if t is not None
        else a.dtype
        if a is not None
        else dtype(bool)
        if "arraymask" in f
        else None
        for a, t, f in zip(arrays, types, flags)
    ]
    if common or None in types:
        inputs = [
            t
            for a, t, f in zip(arrays, types, flags)
            if a is not None and (common or "writeonly" not in f)
        ]
        if not inputs:
            raise TypeError("iterator has no input from which to infer a dtype")
        inferred = inputs[0] if len(inputs) == 1 else result_type(*inputs)
        types = [inferred if common or t is None else t for t in types]
    return tuple(
        t.newbyteorder("=") if "nbo" in f and not t.isnative else t
        for t, f in zip(types, flags)
    )


def _mapped_layout(arrays, axes, fixed):
    if axes is None:
        axes = [None] * len(arrays)
    if len(axes) != len(arrays):
        raise ValueError("one axis mapping per operand is required")
    rank = (
        len(fixed)
        if fixed is not None
        else next((len(row) for row in axes if row is not None), None)
    )
    if rank is None:
        rank = max((a.ndim for a in arrays if a is not None), default=0)
    if rank > 64:
        raise ValueError("too many iterator dimensions")
    maps = []
    shapes = []
    for a, row in zip(arrays, axes):
        if row is None:
            n = rank if a is None else a.ndim
            row = (-1,) * (rank - n) + tuple(range(n))
        else:
            row = tuple(-1 if k is None else operator.index(k) for k in row)
        present = {k for k in row if k != -1}
        n = len(present) if a is None else a.ndim
        if (
            len(row) != rank
            or len(present) != rank - row.count(-1)
            or any(k < 0 or k >= n for k in present)
        ):
            raise ValueError("invalid axis mapping for iterator operand")
        maps.append(row)
        if a is not None:
            shapes.append(tuple(a.shape[k] if k >= 0 else 1 for k in row))
    shape = [1] * rank if fixed is None else [operator.index(n) for n in fixed]
    if any(n < -1 for n in shape):
        raise ValueError("invalid iteration shape")
    for src in shapes:
        for k, n in enumerate(src):
            if n == 1 or n == shape[k]:
                continue
            if shape[k] == -1 or (shape[k] == 1 and (fixed is None or fixed[k] == -1)):
                shape[k] = n
                continue
            msg = []
            for a, row in zip(arrays, maps):
                if a is not None:
                    mapped = tuple("newaxis" if j < 0 else a.shape[j] for j in row)
                    msg.append(f"{a.shape}->{mapped}".replace(" ", "").replace("'", ""))
            raise ValueError(
                "operands could not be broadcast together: "
                + " ".join(msg)
                + " "
                + str(fixed).replace(" ", "")
            )
    shape = tuple(1 if n == -1 else n for n in shape)
    return shape, maps


def _mapped_steps(a, row):
    return tuple(a._strides[k] if k >= 0 and a.shape[k] != 1 else 0 for k in row)


def _overlaps_input(arrays, flags, i):
    output = arrays[i]
    for j, (a, f) in enumerate(zip(arrays, flags)):
        if i == j or a is None or "writeonly" in f:
            continue
        if "overlap_assume_elementwise" in flags[i] & f and (
            a._storage.offset,
            a._offset,
            a.shape,
            a.strides,
            a.dtype,
        ) == (
            output._storage.offset,
            output._offset,
            output.shape,
            output.strides,
            output.dtype,
        ):
            continue
        if np.shares_memory(a, output):
            return True
    return False


class nditer:
    """Traverse strided operands with optional per-run casting and writeback."""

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
        if isinstance(op, (tuple, list)) and len(op) > 2**31 - 1:
            raise ValueError("Too many operands to nditer")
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
            "growinner",
            "ranged",
            "reduce_ok",
        }:
            raise ValueError("invalid iterator flag")
        self._has_index = bool(self._flags & {"c_index", "f_index"})
        self._has_multi_index = "multi_index" in self._flags
        self._external = "external_loop" in self._flags
        self._buffered = "buffered" in self._flags
        self._delayed = "delay_bufalloc" in self._flags
        if self._external and (self.has_index or self.has_multi_index):
            raise ValueError("external loops cannot track individual indices")
        if {"c_index", "f_index"} <= self._flags:
            raise ValueError("only one index order can be tracked")
        if order not in ("C", "F", "K", "A") or casting not in (
            "no",
            "equiv",
            "safe",
            "same_kind",
            "unsafe",
        ):
            raise ValueError("invalid iteration order or casting mode")
        if buffersize < 0:
            raise ValueError("negative buffer size")
        self._buffer_size = operator.index(buffersize) or BUFSIZE
        self._nop = len(values)
        opts = self._options = _operand_flags(values, op_flags)
        self._write = ["readonly" not in f for f in opts]
        self._mask = next((i for i, f in enumerate(opts) if "arraymask" in f), None)
        arrays = [None if v is None else asarray(v) for v in values]
        self._dtypes = _operand_types(
            arrays, op_dtypes, opts, "common_dtype" in self._flags
        )
        self._shape, maps = _mapped_layout(arrays, op_axes, itershape)
        self._itersize = size_of(self._shape)
        if not self.itersize and "zerosize_ok" not in self._flags:
            raise ValueError("iteration of zero-sized operands is not enabled")
        if self.itersize > sys.maxsize:
            raise ValueError("iterator is too large")
        self._axes = list(range(len(self._shape)))
        self._reverse = set()
        layouts = [
            _mapped_steps(a, row) for a, row in zip(arrays, maps) if a is not None
        ]
        if (
            order == "F"
            or order == "A"
            and all(a.flags.f_contiguous for a in arrays if a is not None)
        ):
            self._axes.reverse()
        elif order == "K":
            strides = elementwise_strides(self._shape, layouts)
            self._axes.sort(key=strides.__getitem__, reverse=True)
            # An allocated operand has positive strides. Traversing a
            # reversed input backwards would then reverse the output.
            self._reverse = (
                set()
                if len(layouts) < self.nop
                else {
                    k
                    for k in self._axes
                    if any(s[k] < 0 for s in layouts)
                    and all(s[k] <= 0 for s in layouts)
                }
            )
        self._writeback = []
        self._tails = [()] * self.nop
        self._steps = []
        self._needs_buffer = []
        owner = max(
            (v for v in values if isinstance(v, ndarray) and type(v) is not ndarray),
            key=lambda a: getattr(a, "__array_priority__", 0),
            default=None,
        )
        originals = tuple(arrays)
        for i, (a, t, f, row) in enumerate(zip(originals, self.dtypes, opts, maps)):
            write = self._write[i]
            if (
                t.hasobject or (a is not None and a.dtype.hasobject)
            ) and "refs_ok" not in self._flags:
                raise TypeError("object operands require refs_ok")
            if "arraymask" in f and t.char not in "?B":
                raise TypeError("array mask must be boolean or unsigned byte")
            if a is None:
                if self._buffered and not self._delayed and "readwrite" in f:
                    raise ValueError(
                        "allocated readwrite operands require delay_bufalloc"
                    )
                a = arrays[i] = self._allocate(
                    row, t, None if "no_subtype" in f else owner
                )
                self._tails[i] = t.shape
            broadcast = tuple(
                k < 0 or a.shape[k] == 1 and n != 1 for n, k in zip(self._shape, row)
            )
            if "no_broadcast" in f and any(broadcast):
                raise ValueError(
                    "operand "
                    + str(a.shape).replace(" ", "")
                    + " does not match "
                    + str(self._shape).replace(" ", "")
                )
            if write and any(b and n != 1 for n, b in zip(self._shape, broadcast)):
                if (
                    "reduce_ok" not in self._flags
                    or "readwrite" not in f
                    or "arraymask" in f
                ):
                    raise ValueError("broadcast writes require a readwrite reduction")
            steps = _mapped_steps(a, row)
            needs = False
            if originals[i] is not None:
                if t != a.dtype and (
                    "writeonly" not in f
                    and not can_cast(a, t, casting)
                    or write
                    and not can_cast(t, a.dtype, casting)
                ):
                    raise TypeError("invalid iterator cast")
                mismatch = t != a.dtype or "aligned" in f and not a.flags.aligned
                overlap = (
                    write
                    and "copy_if_overlap" in self._flags
                    and _overlaps_input(originals, opts, i)
                )
                if (
                    overlap
                    or mismatch
                    and (f & {"copy", "updateifcopy"} or not a.ndim and not write)
                ):
                    if write and not overlap and "updateifcopy" not in f:
                        raise TypeError("writable copies require updateifcopy")
                    temp = (
                        a.astype(t, casting="unsafe", subok=False)
                        if "writeonly" not in f
                        else ndarray(a.shape, t)
                    )
                    if write:
                        self._writeback.append((a, temp, a._storage))
                    arrays[i] = a = temp
                    steps = _mapped_steps(a, row)
                elif mismatch:
                    needs = True
            self._steps.append(steps)
            self._needs_buffer.append(needs)
        if self._mask is not None:
            masksteps = self._steps[self._mask]
            for steps, f in zip(self._steps, opts):
                if "writemasked" in f and any(
                    m and not d for m, d in zip(masksteps, steps)
                ):
                    raise ValueError("mask varies along a reduction dimension")
        self._operands = tuple(arrays)
        self._range = (0, self.itersize)
        self._children = []
        self._buffers = {}
        self._configure_runs()
        self._pos = self._seek_start = 0
        self._started = False
        if not self._delayed:
            self._load()
        for a, temp, storage in self._writeback:
            temp._writebackifcopy = True
            a._storage = storage.toreadonly()
        self._closed = False

    def _allocate(self, row, t, owner):
        dims = [1] * (len(row) - row.count(-1))
        strides = [0] * len(dims)
        step = size_of(t.shape)
        for k in reversed(self._axes):
            if row[k] != -1:
                dims[row[k]] = self._shape[k]
                strides[row[k]] = step
                step *= self._shape[k]
        result = ndarray(tuple(dims), t)
        result._strides = tuple(strides) + c_strides(t.shape)
        if owner is not None:
            try:
                result = owner.__array_wrap__(result)
            except ValueError as e:
                raise RuntimeError(
                    "cannot allocate output with the input subtype"
                ) from e
        return result

    def _configure_runs(self):
        # Walk from the fastest axis outwards. Merge only if every operand
        # (including a tracked flat index) continues at a constant stride.
        shape = self._shape
        index_steps = (
            c_strides(shape)
            if "c_index" in self._flags
            else c_strides(shape[::-1])[::-1]
        )
        dims = []
        runs = []
        for k in reversed(self._axes):
            sign = -1 if k in self._reverse else 1
            strides = tuple(sign * s[k] for s in self._steps)
            if self.has_index:
                strides += (sign * index_steps[k],)
            if shape[k] == 1 and not self.has_multi_index:
                continue
            if (
                dims
                and not self.has_multi_index
                and all(s == step * dims[-1] for s, step in zip(strides, runs[-1]))
            ):
                dims[-1] *= shape[k]
            else:
                dims.append(shape[k])
                runs.append(strides)
        if not dims and shape:
            dims = [1]
            runs = [(0,) * self.nop]
        self._dims = tuple(dims)
        self._ndim = len(dims)
        self._runs = runs
        self._inner = runs[0][: self.nop] if runs else (0,) * self.nop
        self._run = dims[0] if dims else 1
        # A scalar reduction can consume a whole buffered span even when
        # the other operands repeat along outer axes.
        self._gather = set()
        if (
            self._buffered
            and self._external
            and self._run < self.itersize
            and any(self._write)
            and all(not w or not any(s) for w, s in zip(self._write, self._steps))
            and self._mask is None
        ):
            self._gather = {i for i, s in enumerate(self._steps) if any(s)}
            self._run = self.itersize
        for i, f in enumerate(self._options):
            if "contig" in f and self._inner[i] != 1:
                self._needs_buffer[i] = True
        if not self._buffered and any(self._needs_buffer):
            raise TypeError("Iterator operand required buffering or copying")
        self._transfer = [
            i for i, b in enumerate(self._needs_buffer) if b or i in self._gather
        ]
        self._limit = (
            self._buffer_size
            if self._buffered and (self._transfer or "growinner" not in self._flags)
            else self._run
        )

    @property
    def dtypes(self):
        return self._dtypes

    @property
    def has_index(self):
        return self._has_index

    @property
    def has_multi_index(self):
        return self._has_multi_index

    @property
    def itersize(self):
        return self._itersize

    @property
    def ndim(self):
        return self._ndim

    @property
    def nop(self):
        return self._nop

    @property
    def operands(self):
        if self._closed:
            raise ValueError("iterator is closed")
        return self._operands

    @property
    def has_delayed_bufalloc(self):
        return self._delayed

    @property
    def iterationneedsapi(self):
        return any(t.hasobject for t in self.dtypes)

    def debug_print(self, /):
        """Print live iteration state using Python object addresses."""

        def pointers(items):
            return " ".join(hex(id(x)) if x is not None else "0x0" for x in items)

        def line(label, *values):
            print("| " + label + ":", *values)

        arrays = self.operands
        reduction = [
            w and any(n > 1 and s == 0 for s, n in zip(steps, self._shape))
            for w, steps in zip(self._write, self._steps)
        ]
        names = []
        if self._buffered:
            names.append("BUFFER")
        if any(reduction):
            names.append("REDUCE")
        names.extend(
            sorted(f.upper() for f in self._flags if f not in ("buffered", "reduce_ok"))
        )
        transfer = [
            self._buffers[i][1] if i in self._buffers else None for i in range(self.nop)
        ]
        raw = [a._storage.raw for a in arrays]
        print("------ BEGIN ITERATOR DUMP ------")
        line("Iterator Address", hex(id(self)))
        line("ItFlags", *names)
        line("NDim", self.ndim)
        line("NOp", self.nop)
        line("IterSize", self.itersize)
        line("IterStart", self._range[0])
        line("IterEnd", self._range[1])
        line("IterIndex", self.iterindex)
        line("Iterator SizeOf", sys.getsizeof(self))
        line("BufferData SizeOf", sys.getsizeof(self._buffers))
        line("AxisData SizeOf", sys.getsizeof(self._runs))
        print("|")
        line("Perm", *(len(self._axes) - k - 1 for k in reversed(self._axes)))
        line("DTypes", pointers(self.dtypes))
        line("DTypes", *map(repr, self.dtypes))
        line("InitDataPtrs", pointers(raw))
        line(
            "BaseOffsets",
            *(a._offset * a._storage.pitch + a._storage.offset for a in arrays),
        )
        line("Ptrs", pointers(a._storage for a in arrays))
        line(
            "User/buffer ptrs",
            pointers(
                buf._storage.raw if buf is not None else base
                for buf, base in zip(transfer, raw)
            ),
        )
        line("Operands", pointers(arrays))
        line("Operand DTypes", *(repr(a.dtype) for a in arrays))
        line("OpItFlags")
        for i, f in enumerate(self._options):
            opts = []
            if "writeonly" not in f:
                opts.append("READ")
            if self._write[i]:
                opts.append("WRITE")
            if self.dtypes[i] != arrays[i].dtype:
                opts.append("CAST")
            if reduction[i]:
                opts.append("REDUCE")
            line(f"  Flags[{i}]", *opts)
        if self._buffered:
            print("|")
            line("BufferData")
            line("  BufferSize", min(self._buffer_size, self.itersize))
            length = self._end - self._begin if self._buffers else self._span
            line("  Size", length)
            line("  BufIterEnd", self._end if self._buffers else self._pos + length)
            line("  BUFFER CoreSize", self._run)
            if any(reduction):
                line("  REDUCE Pos", self._pos // max(1, self._run))
                line("  REDUCE OuterSize", size_of(self._dims[1:]))
                line("  REDUCE OuterDim", max(self.ndim - 1, 0))
            line(
                "  Strides",
                *(
                    self._buffers[i][2] * t.itemsize
                    if i in self._buffers
                    else self._inner[i] * arrays[i].itemsize
                    for i, t in enumerate(self.dtypes)
                ),
            )
            if any(reduction):
                outer = self._runs[1] if self.ndim > 1 else (0,) * self.nop
                line(
                    "  REDUCE Outer Strides",
                    *(
                        t.itemsize * self._run
                        if s and i in self._buffers
                        else arrays[i].itemsize * s
                        for i, (s, t) in enumerate(zip(outer, self.dtypes))
                    ),
                )
                line("  REDUCE Outer Ptrs", pointers(raw))
            line("  ReadTransferFn", pointers([type(self)._load]))
            line("  ReadTransferData", pointers(self._buffers.values()))
            line("  WriteTransferFn", pointers([type(self)._flush]))
            line("  WriteTransferData", pointers(self._writeback))
            line("  Buffers", pointers(transfer))
        print("|")
        pos = self._pos
        for k, (dim, run) in enumerate(zip(self._dims, self._runs)):
            pos, index = divmod(pos, max(1, dim))
            line(f"AxisData[{k}]")
            line("  Shape", dim)
            line("  Index", index)
            line("  Strides", *(v * a.itemsize for v, a in zip(run, arrays)))
        print("------- END ITERATOR DUMP -------")

    def copy(self, /):
        import copy

        result = copy.copy(self)
        result._children = []
        result._flags = self._flags.copy()
        result._writeback = []
        result._operands = tuple(a for a in self.operands)
        result._dtypes = tuple(t for t in self.dtypes)
        result._needs_buffer = self._needs_buffer.copy()
        result._buffers = {
            i: (src, temp.copy(), step)
            for i, (src, temp, step) in self._buffers.items()
        }
        return result

    def __delattr__(self, name):
        if not name.startswith("_"):
            raise AttributeError(name)
        super().__delattr__(name)

    def remove_multi_index(self, /):
        self._flush()
        self._flags.discard("multi_index")
        self._has_multi_index = False
        self._configure_runs()
        self.reset()

    def remove_axis(self, i, /):
        k = normalize_axis_index(i, len(self._shape))
        self._flush()
        self._shape = self._shape[:k] + self._shape[k + 1 :]
        self._steps = [s[:k] + s[k + 1 :] for s in self._steps]
        self._axes = [x - (x > k) for x in self._axes if x != k]
        self._reverse = {x - (x > k) for x in self._reverse if x != k}
        self._itersize = size_of(self._shape)
        self._range = (0, self.itersize)
        self._configure_runs()
        self.reset()

    def enable_external_loop(self, /):
        if self.has_index or self.has_multi_index:
            raise ValueError(
                "Iterator flag EXTERNAL_LOOP cannot be used with index tracking"
            )
        self._flush()
        self._external = True
        self._flags.add("external_loop")
        self._configure_runs()
        self.reset()

    @property
    def shape(self):
        if self.finished:
            raise ValueError("iterator is past the end")
        return self._shape if self.has_multi_index else self._dims

    @property
    def finished(self):
        return self._pos >= self._range[1]

    @property
    def iterindex(self):
        return self._pos

    @iterindex.setter
    def iterindex(self, n):
        if self._external:
            raise ValueError("cannot seek within an external loop")
        n = operator.index(n)
        if not self._range[0] <= n < self._range[1]:
            raise IndexError("iterator index out of bounds")
        if self._buffers and self._begin <= n < self._end:
            # Seeking inside an owned buffer must not publish pending writes.
            self._pos = n
            self._started = False
            self._sync()
        else:
            self._seek(n)

    @property
    def iterrange(self):
        return self._range

    @iterrange.setter
    def iterrange(self, limits):
        if "ranged" not in self._flags:
            raise ValueError("ranged iteration is disabled")
        start, end = limits
        if not 0 <= start <= end <= self.itersize:
            raise ValueError("invalid iterator range")
        self._range = (start, end)
        self.reset()

    def _coords(self, pos=None):
        if self._delayed:
            raise ValueError("iterator requires reset before first use")
        if self.finished:
            raise ValueError("iterator is past the end")
        coords = [0] * len(self._shape)
        p = self._pos if pos is None else pos
        for k in reversed(self._axes):
            p, r = divmod(p, self._shape[k])
            coords[k] = self._shape[k] - 1 - r if k in self._reverse else r
        return tuple(coords)

    @property
    def multi_index(self):
        if not self.has_multi_index:
            raise ValueError("multi-index tracking is disabled")
        if self._buffered and not self._delayed and not self.finished:
            # The coordinate tracks the start of the current buffer, while
            # iterindex advances for each element within that buffer.
            start = self._seek_start
            if (
                start == 0
                and self.itersize <= self._buffer_size
                and not any(
                    w and any(not step and n > 1 for n, step in zip(self._shape, s))
                    for w, s in zip(self._write, self._steps)
                )
            ):
                return self._coords(0)
            origin = max(start, self._pos - self._pos % self._run)
            return self._coords(self._pos - (self._pos - origin) % self._limit)
        return self._coords()

    @multi_index.setter
    def multi_index(self, coords):
        if not self.has_multi_index:
            raise ValueError("multi-index tracking is disabled")
        self._set_coords(coords)

    def _set_coords(self, coords):
        pos = 0
        if len(coords) != len(self._shape):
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
        steps = (
            c_strides(self._shape)
            if "c_index" in self._flags
            else c_strides(self._shape[::-1])[::-1]
        )
        return sum(x * s for x, s in zip(coord, steps))

    @index.setter
    def index(self, n):
        if not self.has_index:
            raise ValueError("index tracking is disabled")
        if not 0 <= n < self.itersize:
            raise IndexError("index out of bounds")
        coords = [0] * len(self._shape)
        axes = range(len(coords))
        for k in reversed(axes) if "c_index" in self._flags else axes:
            n, coords[k] = divmod(n, self._shape[k])
        self._set_coords(coords)

    @property
    def _span(self):
        return min(
            self._limit, self._run - self._pos % self._run, self._range[1] - self._pos
        )

    def _offset(self, i, coords):
        return self._operands[i]._offset + sum(
            x * s for x, s in zip(coords, self._steps[i])
        )

    def _load(self):
        if not self._transfer or self.finished:
            return
        start = self._pos
        count = self._span
        coords = self._coords()
        pending = {}
        for i in self._transfer:
            a = self._operands[i]
            step = self._inner[i]
            reduce = self._write[i] and not step
            n = 1 if reduce else count
            if i in self._gather:
                source = ndarray((n,), a.dtype)
                for j in range(n):
                    source._storage[j] = a._storage[
                        self._offset(i, self._coords(start + j))
                    ]
            else:
                source = _view(
                    a, (n,), (step,), self._offset(i, coords), self._write[i]
                )
            temp = (
                ndarray((n,), self.dtypes[i])
                if "writeonly" in self._options[i]
                else source.astype(
                    self.dtypes[i], order="C", casting="unsafe", subok=False
                )
            )
            pending[i] = (source, temp, 0 if reduce else 1)
        self._begin = start
        self._end = start + count
        self._buffers = pending

    def _flush(self):
        if not self._buffers:
            return
        pending, self._buffers = self._buffers, {}
        for i, (source, temp, step) in pending.items():
            if not self._write[i]:
                continue
            if "writemasked" in self._options[i]:
                j = self._mask
                if j in pending:
                    mask = pending[j][1][: source.size]
                else:
                    mask = _view(
                        self._operands[j],
                        source.shape,
                        (self._inner[j],),
                        self._offset(j, self._coords(self._begin)),
                        False,
                    )
                np.copyto(
                    source, temp, casting="unsafe", where=mask.astype(bool, copy=False)
                )
            else:
                source[...] = temp

    @property
    def value(self):
        coords = self._coords()
        results = []
        for i, (a, write, step, tail) in enumerate(
            zip(self._operands, self._write, self._inner, self._tails)
        ):
            if i in self._buffers:
                _, a, step = self._buffers[i]
                pos = a._offset + (self._pos - self._begin) * step
            else:
                pos = self._offset(i, coords)
            shape = tail
            strides = c_strides(tail) if tail else ()
            if self._external:
                shape = (self._span,) + shape
                strides = (step,) + strides
            results.append(_view(a, shape, strides, pos, write))
        return results[0] if self.nop == 1 else tuple(results)

    @property
    def itviews(self):
        if self._buffered:
            raise ValueError("iterator views are unavailable during buffered iteration")
        views = []
        for i, a in enumerate(self.operands):
            start = a._offset + sum(
                self._steps[i][k] * (self._shape[k] - 1) for k in self._reverse
            )
            steps = tuple(r[i] for r in reversed(self._runs))
            views.append(
                _view(
                    a,
                    self._dims[::-1] + self._tails[i],
                    steps + c_strides(self._tails[i]),
                    start,
                    self._write[i],
                )
            )
        return tuple(views)

    def __iter__(self):
        return self

    def __len__(self):
        return self.nop

    def __getitem__(self, i):
        values = self.value
        return (values,)[i] if self.nop == 1 else values[i]

    def __setitem__(self, i, x):
        if isinstance(i, slice):
            for target, v in zip(self[i], x, strict=True):
                target[...] = v
        else:
            self[i][...] = x

    def __delitem__(self, i):
        raise TypeError("cannot delete an iterator operand")

    def reset(self, /):
        self._delayed = False
        self._seek(self._range[0])

    def _seek(self, n):
        if self._closed:
            raise ValueError("iterator is closed")
        self._flush()
        self._pos = self._seek_start = n
        self._started = False
        self._load()
        self._sync()

    def _sync(self):
        if self._children and not self.finished:
            child = self._children[0]
            child._flush()
            coords = self._coords()
            for i, dest in enumerate(child.operands):
                dest._offset = self._offset(i, coords)
            child.reset()

    def iternext(self, /):
        if self.finished:
            return False
        n = self._pos + (self._span if self._external else 1)
        refill = bool(self._buffers) and n >= self._end
        if refill:
            self._flush()
        self._pos = n
        if refill:
            try:
                self._load()
            except Exception:
                self._pos = self._range[1]
                raise
        self._sync()
        return not self.finished

    def __next__(self):
        if self._started:
            self.iternext()
        if self.finished:
            raise StopIteration
        self._started = True
        return self.value

    def close(self, /):
        if self._closed:
            return
        try:
            self._flush()
        finally:
            self._closed = True
            self._pos = self._range[1]
            for a, temp, storage in self._writeback:
                a._storage = storage
                temp._writebackifcopy = False
            for a, temp, _ in self._writeback:
                a[...] = temp
            self._writeback.clear()
            self._operands = ()

    def __del__(self):
        if getattr(self, "_closed", True):
            return
        if self._writeback or any(self._write[i] for i in self._buffers):
            import warnings

            warnings.warn(
                "Iterator was not closed before deallocation. Pending data will be written back.",
                RuntimeWarning,
                stacklevel=2,
            )
            self.close()

    def __enter__(self):
        if self._closed:
            raise RuntimeError("iterator is closed")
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

    if isinstance(op, (tuple, list)) and len(op) > 2**31 - 1:
        raise ValueError("Too many operands to nditer")
    arrays = broadcast_arrays(*(op if isinstance(op, (tuple, list)) else [op]))
    dims = arrays[0].ndim
    groups = [tuple(normalize_axis_index(k, dims) for k in group) for group in axes]
    if len(groups) < 2 or len({k for g in groups for k in g}) != sum(map(len, groups)):
        raise ValueError("expected distinct groups of axes")
    # A copy belongs to the whole traversal. Buffered transfers, however,
    # belong to the innermost loop and must follow the outer position.
    common_flags = set(flags or ()) - {"external_loop", "buffered", "delay_bufalloc"}
    owner = None
    if "buffered" not in (flags or ()) and op_dtypes is not None:
        owner = nditer(arrays, common_flags, op_flags, op_dtypes, order, casting)
        arrays = owner.operands
        op_dtypes = None
    iterators = []
    for level, group in enumerate(groups):
        inner = level == len(groups) - 1
        views = [
            a._view(
                tuple(a.shape[k] for k in group),
                tuple(a._strides[k] for k in group),
                a._offset,
            )
            for a in arrays
        ]
        iterator = nditer(
            views,
            flags if inner else common_flags,
            op_flags,
            op_dtypes if inner else None,
            order,
            casting,
            buffersize=buffersize,
        )
        if iterators:
            iterators[-1]._children.append(iterator)
        elif owner is not None:
            iterator._writeback, owner._writeback = owner._writeback, []
        iterators.append(iterator)
    iterators[0].reset()
    return tuple(iterators)


# numpy/lib/_function_base_impl.py
_DIMENSION_NAME = r"\w+"
_CORE_DIMENSION_LIST = f"(?:{_DIMENSION_NAME}(?:,{_DIMENSION_NAME})*)?"
_ARGUMENT = rf"\({_CORE_DIMENSION_LIST}\)"
_ARGUMENT_LIST = f"{_ARGUMENT}(?:,{_ARGUMENT})*"
_SIGNATURE = f"^{_ARGUMENT_LIST}->{_ARGUMENT_LIST}$"


def _parse_gufunc_signature(signature):

    signature = re.sub(r"\s+", "", signature)

    if not re.match(_SIGNATURE, signature):
        raise ValueError(f"not a valid gufunc signature: {signature}")
    return tuple(
        [
            tuple(re.findall(_DIMENSION_NAME, arg))
            for arg in re.findall(_ARGUMENT, arg_list)
        ]
        for arg_list in signature.split("->")
    )


def _update_dim_sizes(dim_sizes, arg, core_dims):

    if not core_dims:
        return

    num_core_dims = len(core_dims)
    if arg.ndim < num_core_dims:
        raise ValueError(
            "%d-dimensional argument does not have enough "
            "dimensions for all core dimensions %r" % (arg.ndim, core_dims)
        )

    core_shape = arg.shape[-num_core_dims:]
    for dim, size in zip(core_dims, core_shape):
        if dim in dim_sizes:
            if size != dim_sizes[dim]:
                raise ValueError(
                    "inconsistent size for core dimension %r: %r vs %r"
                    % (dim, size, dim_sizes[dim])
                )
        else:
            dim_sizes[dim] = size


def _parse_input_dimensions(args, input_core_dims):

    broadcast_args = []
    dim_sizes = {}
    for arg, core_dims in zip(args, input_core_dims):
        _update_dim_sizes(dim_sizes, arg, core_dims)
        ndim = arg.ndim - len(core_dims)
        broadcast_args.append(arg.shape[:ndim])
    broadcast_shape = broadcast_shapes(*broadcast_args)
    return broadcast_shape, dim_sizes


def _calculate_shapes(broadcast_shape, dim_sizes, list_of_core_dims):

    return [
        broadcast_shape + tuple(dim_sizes[dim] for dim in core_dims)
        for core_dims in list_of_core_dims
    ]


def _create_arrays(broadcast_shape, dim_sizes, list_of_core_dims, dtypes, results=None):

    shapes = _calculate_shapes(broadcast_shape, dim_sizes, list_of_core_dims)
    if dtypes is None:
        dtypes = [None] * len(shapes)
    if results is None:
        arrays = tuple(
            np.empty(shape=shape, dtype=dtype) for shape, dtype in zip(shapes, dtypes)
        )
    else:
        arrays = tuple(
            np.empty_like(result, shape=shape, dtype=dtype)
            for result, shape, dtype in zip(results, shapes, dtypes)
        )
    return arrays


def _get_vectorize_dtype(dtype):
    if dtype.char in "SU":
        return dtype.char
    return dtype


class vectorize:
    """Apply a Python function over broadcast or generalized core dimensions."""

    def __init__(
        self,
        pyfunc=np._NoValue,
        otypes=None,
        doc=None,
        excluded=None,
        cache=False,
        signature=None,
    ):

        if (pyfunc != np._NoValue) and (not callable(pyfunc)):
            # Splitting the error message to keep
            # the length below 79 characters.
            part1 = "When used as a decorator, "
            part2 = "only accepts keyword arguments."
            raise TypeError(part1 + part2)

        self.pyfunc = pyfunc
        self.cache = cache
        self.signature = signature
        if pyfunc != np._NoValue and hasattr(pyfunc, "__name__"):
            self.__name__ = pyfunc.__name__

        self._ufunc = {}  # Caching to improve default performance
        self._doc = None
        self.__doc__ = doc
        if doc is None and hasattr(pyfunc, "__doc__"):
            self.__doc__ = pyfunc.__doc__
        else:
            self._doc = doc

        if isinstance(otypes, str):
            for char in otypes:
                if char not in np.typecodes["All"]:
                    raise ValueError(f"Invalid otype specified: {char}")
        elif np.iterable(otypes):
            otypes = [_get_vectorize_dtype(np.dtype(x)) for x in otypes]
        elif otypes is not None:
            raise ValueError("Invalid otype specification")
        self.otypes = otypes

        # Excluded variable support
        if excluded is None:
            excluded = set()
        self.excluded = set(excluded)

        if signature is not None:
            self._in_and_out_core_dims = _parse_gufunc_signature(signature)
        else:
            self._in_and_out_core_dims = None

    def _init_stage_2(self, pyfunc, *args, **kwargs):
        self.__name__ = pyfunc.__name__
        self.pyfunc = pyfunc
        if self._doc is None:
            self.__doc__ = pyfunc.__doc__
        else:
            self.__doc__ = self._doc

    def _call_as_normal(self, *args, **kwargs):
        """
        Return arrays with the results of `pyfunc` broadcast (vectorized) over
        `args` and `kwargs` not in `excluded`.
        """
        excluded = self.excluded
        if not kwargs and not excluded:
            func = self.pyfunc
            vargs = args
        else:
            # The wrapper accepts only positional arguments: we use `names` and
            # `inds` to mutate `the_args` and `kwargs` to pass to the original
            # function.
            nargs = len(args)

            names = [_n for _n in kwargs if _n not in excluded]
            inds = [_i for _i in range(nargs) if _i not in excluded]
            the_args = list(args)

            def func(*vargs):
                for _n, _i in enumerate(inds):
                    the_args[_i] = vargs[_n]
                kwargs.update(zip(names, vargs[len(inds) :]))
                return self.pyfunc(*the_args, **kwargs)

            vargs = [args[_i] for _i in inds]
            vargs.extend([kwargs[_n] for _n in names])

        return self._vectorize_call(func=func, args=vargs)

    def __call__(self, *args, **kwargs):
        if self.pyfunc is np._NoValue:
            self._init_stage_2(*args, **kwargs)
            return self

        return self._call_as_normal(*args, **kwargs)

    def _get_ufunc_and_otypes(self, func, args):
        """Return (ufunc, otypes)."""
        # frompyfunc will fail if args is empty
        if not args:
            raise ValueError("args can not be empty")

        if self.otypes is not None:
            otypes = self.otypes

            # self._ufunc is a dictionary whose keys are the number of
            # arguments (i.e. len(args)) and whose values are ufuncs created
            # by frompyfunc. len(args) can be different for different calls if
            # self.pyfunc has parameters with default values.  We only use the
            # cache when func is self.pyfunc, which occurs when the call uses
            # only positional arguments and no arguments are excluded.

            nin = len(args)
            nout = len(self.otypes)
            if func is not self.pyfunc or nin not in self._ufunc:
                ufunc = frompyfunc(func, nin, nout)
            else:
                ufunc = None  # We'll get it from self._ufunc
            if func is self.pyfunc:
                ufunc = self._ufunc.setdefault(nin, ufunc)
        else:
            # Get number of outputs and output types by calling the function on
            # the first entries of args.  We also cache the result to prevent
            # the subsequent call when the ufunc is evaluated.
            # Assumes that ufunc first evaluates the 0th elements in the input
            # arrays (the input values are not checked to ensure this)
            args = [asarray(a) for a in args]
            if builtins.any(arg.size == 0 for arg in args):
                raise ValueError(
                    "cannot call `vectorize` on size 0 inputs unless `otypes` is set"
                )

            inputs = [arg.flat[0] for arg in args]
            outputs = func(*inputs)

            # Performance note: profiling indicates that -- for simple
            # functions at least -- this wrapping can almost double the
            # execution time.
            # Hence we make it optional.
            if self.cache:
                _cache = [outputs]

                def _func(*vargs):
                    if _cache:
                        return _cache.pop()
                    else:
                        return func(*vargs)
            else:
                _func = func

            if isinstance(outputs, tuple):
                nout = len(outputs)
            else:
                nout = 1
                outputs = (outputs,)

            otypes = "".join([asarray(outputs[_k]).dtype.char for _k in range(nout)])

            # Performance note: profiling indicates that creating the ufunc is
            # not a significant cost compared with wrapping so it seems not
            # worth trying to cache this.
            ufunc = frompyfunc(_func, len(args), nout)

        return ufunc, otypes

    def _vectorize_call(self, func, args):
        """Vectorized call to `func` over positional `args`."""
        if self.signature is not None:
            res = self._vectorize_call_with_signature(func, args)
        elif not args:
            res = func()
        else:
            ufunc, otypes = self._get_ufunc_and_otypes(func=func, args=args)
            # gh-29196: `dtype=object` should eventually be removed
            args = [np.asanyarray(a, dtype=object) for a in args]
            outputs = ufunc(*args, out=...)

            if ufunc.nout == 1:
                res = np.asanyarray(outputs, dtype=otypes[0])
            else:
                res = tuple(np.asanyarray(x, dtype=t) for x, t in zip(outputs, otypes))
        return res

    def _vectorize_call_with_signature(self, func, args):
        """Vectorized call over positional arguments with a signature."""
        input_core_dims, output_core_dims = self._in_and_out_core_dims

        if len(args) != len(input_core_dims):
            raise TypeError(
                "wrong number of positional arguments: "
                "expected %r, got %r" % (len(input_core_dims), len(args))
            )
        args = tuple(np.asanyarray(arg) for arg in args)

        broadcast_shape, dim_sizes = _parse_input_dimensions(args, input_core_dims)
        input_shapes = _calculate_shapes(broadcast_shape, dim_sizes, input_core_dims)
        args = [
            np.broadcast_to(arg, shape, subok=True)
            for arg, shape in zip(args, input_shapes)
        ]

        outputs = None
        otypes = self.otypes
        nout = len(output_core_dims)

        for index in np.ndindex(*broadcast_shape):
            results = func(*(arg[index] for arg in args))

            n_results = len(results) if isinstance(results, tuple) else 1

            if nout != n_results:
                raise ValueError(
                    "wrong number of outputs from pyfunc: expected %r, got %r"
                    % (nout, n_results)
                )

            if nout == 1:
                results = (results,)

            if outputs is None:
                for result, core_dims in zip(results, output_core_dims):
                    _update_dim_sizes(dim_sizes, result, core_dims)

                outputs = _create_arrays(
                    broadcast_shape, dim_sizes, output_core_dims, otypes, results
                )

            for output, result in zip(outputs, results):
                output[index] = result

        if outputs is None:
            # did not call the function even once
            if otypes is None:
                raise ValueError(
                    "cannot call `vectorize` on size 0 inputs unless `otypes` is set"
                )
            if builtins.any(
                dim not in dim_sizes for dims in output_core_dims for dim in dims
            ):
                raise ValueError(
                    "cannot call `vectorize` with a signature "
                    "including new output dimensions on size 0 "
                    "inputs"
                )
            outputs = _create_arrays(
                broadcast_shape, dim_sizes, output_core_dims, otypes
            )

        return outputs[0] if nout == 1 else outputs
