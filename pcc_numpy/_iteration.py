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
from ._sorting import _merge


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
