"""Broadcast iteration, output validation and the ufunc protocol."""

from ._core._exceptions import _UFuncNoLoopError, _UFuncOutputCastingError
from ._dtype import can_cast, result_type
from ._dtype import dtype as descriptor
from ._errors import report
from ._layout import broadcast_shape, broadcast_strides, offsets
from ._loops import COMPARISONS, LOGICAL, MATRIX, compute, loop_types
from ._time import rescale

_MISSING = object()
_SIGNATURES = {
    "matmul": "(n?,k),(k,m?)->(n?,m?)",
    "matvec": "(m,n),(n)->(m)",
    "vecmat": "(n),(n,m)->(m)",
    "vecdot": "(n),(n)->()",
}


def output_tuple(out, n):
    from ._array import ndarray

    if out is None:
        return (None,) * n
    if not isinstance(out, tuple):
        out = (out,)
    if len(out) != n:
        raise ValueError("incorrect number of outputs")
    for target in out:
        if target is not None:
            if not isinstance(target, ndarray):
                raise TypeError("out must contain arrays")
            if target._data.readonly:
                raise ValueError("output is read-only")
    return out


def finish(result, out=None, mask=None):
    if out is None:
        return result if result.ndim else result[()]
    if result.shape != out.shape:
        raise ValueError("output shape does not match the result")
    if mask is None:
        out[...] = result
    else:
        for i, j in enumerate(offsets(out.shape, out._strides, out._offset)):
            if mask[i]:
                out._data[j] = out.dtype.convert(result._data[i], casting=True)
    return out


def _matrix(name, a, b, dt):
    from ._array import ndarray

    if not a.ndim or not b.ndim:
        raise ValueError("matrix operands need at least one dimension")
    if (name == "matvec" and a.ndim < 2) or (name == "vecmat" and b.ndim < 2):
        raise ValueError("expected a matrix operand")
    left_vec = a.ndim == 1 or name in ("vecdot", "vecmat")
    right_vec = b.ndim == 1 or name in ("vecdot", "matvec")
    shape_a = a.shape[:-1] if left_vec else a.shape[:-2]
    shape_b = b.shape[:-1] if right_vec else b.shape[:-2]
    batch = broadcast_shape(shape_a, shape_b)
    rows, depth = (1, a.shape[-1]) if left_vec else a.shape[-2:]
    inner, cols = (b.shape[-1], 1) if right_vec else b.shape[-2:]
    if depth != inner:
        raise ValueError("inner dimensions must match")
    result = ndarray(
        batch + (() if left_vec else (rows,)) + (() if right_vec else (cols,)), dt
    )
    sa = broadcast_strides(shape_a, a._strides[: len(shape_a)], batch)
    sb = broadcast_strides(shape_b, b._strides[: len(shape_b)], batch)
    da = 0 if left_vec else a._strides[-2]
    db = 0 if right_vec else b._strides[-1]
    step = b._strides[-1 if right_vec else -2]
    k = 0
    for p, q in zip(
        offsets(batch, sa, a._offset), offsets(batch, sb, b._offset), strict=True
    ):
        for i in range(rows):
            for j in range(cols):
                u = p + i * da
                v = q + j * db
                total = 0
                for _ in range(depth):
                    x = dt.convert(a._data[u], casting=True)
                    if name in ("vecdot", "vecmat") and dt.kind == "c":
                        x = x.conjugate()
                    product = x * dt.convert(b._data[v], casting=True)
                    if dt.kind == "c" and dt.itemsize == 8:
                        product = dt.convert(product, casting=True)
                        total = dt.convert(total + product, casting=True)
                    else:
                        total += product
                    u += a._strides[-1]
                    v += step
                result._data[k] = dt.convert(total, casting=True)
                k += 1
    return result


def _operands(args):
    from ._array import asarray

    arrays = tuple(asarray(x) for x in args)
    sources = [
        x if type(x) in (bool, int, float, complex) else a
        for x, a in zip(args, arrays, strict=True)
    ]
    return arrays, result_type(*sources)


def _inputs(name, args, arrays, dt, casting):
    for index, (value, a) in enumerate(zip(args, arrays, strict=True)):
        if name == "ldexp" and index == 1 or name in LOGICAL and casting == "same_kind":
            continue
        if type(value) in (int, float, complex, bool):
            if type(value) is int and dt.kind in "iu":
                # A weak integer fits the destination by value, even for unsigned loops.
                if name not in COMPARISONS:
                    dt.convert(value)
                continue
            if casting == "same_kind" and not can_cast(a.dtype, dt, casting):
                raise TypeError("invalid input cast")
        elif dt.kind not in "mM" and not can_cast(a.dtype, dt, casting):
            raise TypeError(f"cannot cast input from {a.dtype} to {dt}")


def _cast(x, source, dt, name, index):
    if source.kind in "mM" and dt.kind in "mM":
        return rescale(x, source.unit, dt.unit, source.kind == "M")
    if (name == "ldexp" and index == 1) or (
        name in COMPARISONS and source.kind in "iu" and dt.kind in "iu"
    ):
        return x
    return dt.convert(x, casting=True)


def _run(f, values, dt, flags):
    if f._function is not None:
        return f._function(*values)
    return compute(
        f.__name__, values[0], values[1] if len(values) > 1 else None, dt, flags
    )


def _store(value, dt, flags):
    v = dt.convert(value, casting=True)
    if dt.kind == "f" and value != 0:
        if abs(v) == float("inf") and abs(value) != float("inf"):
            flags.add("over")
        elif not v:
            flags.add("under")
    return v


def _override(f, method, operands, kwargs):
    """Consult foreign array implementations before coercing the operands."""
    from ._array import ndarray

    out = kwargs.get("out")
    targets = () if out is None else (out if isinstance(out, tuple) else (out,))
    candidates = []
    for value in operands + targets:
        typ = type(value)
        if (
            typ in (ndarray, int, bool, float, complex, list, tuple)
            or typ in candidates
        ):
            continue
        handler = getattr(typ, "__array_ufunc__", _MISSING)
        if handler is _MISSING:
            continue
        if handler is None:
            raise TypeError("operand refuses ufunc dispatch")
        pos = next(
            (i for i, t in enumerate(candidates) if issubclass(typ, t)), len(candidates)
        )
        candidates.insert(pos, typ)
    if not candidates:
        return _MISSING
    if targets:
        kwargs["out"] = targets
    for typ in candidates:
        value = next(v for v in operands + targets if type(v) is typ)
        result = value.__array_ufunc__(f, method, *operands, **kwargs)
        if result is not NotImplemented:
            return result
    raise TypeError(f"all operands returned NotImplemented for {f.__name__}")


class ufunc:
    """A scalar operation with dtype selection and a strided array interface."""

    def __init__(
        self, name, nin, identity=None, nout=1, function=None, reorderable=False
    ):
        self.__name__ = name
        self.nin = nin
        self.nout = nout
        self.nargs = nin + nout
        self.identity = identity
        self.signature = _SIGNATURES.get(name)
        self._function = function
        self._reorderable = reorderable or identity is not None

    def __repr__(self):
        return f"<ufunc '{self.__name__}'>"

    @property
    def types(self):
        if self._function is not None:
            return ["O" * self.nin + "->" + "O" * self.nout]
        result = []
        for code in "?bBhHiIlLqQefdFD":
            dt = descriptor(code)
            try:
                inputs = (dt,) * self.nin
                if self.__name__ == "ldexp":
                    inputs = (dt, descriptor("i"))
                calc, output = loop_types(self.__name__, inputs, dt)
                if calc == dt:
                    result.append(
                        "".join(t.char for t in inputs)
                        + "->"
                        + "".join(t.char for t in output)
                    )
            except TypeError:
                continue
        if self.__name__ == "isnat":
            return ["M->?", "m->?"]
        return result

    @property
    def ntypes(self):
        return len(self.types)

    def resolve_dtypes(
        self, dtypes, *, signature=None, casting="same_kind", reduction=False
    ):
        if len(dtypes) != self.nargs:
            raise TypeError("wrong number of dtypes")
        inputs = dtypes[: self.nin]
        if reduction:
            if self.nin != 2 or self.nout != 1:
                raise ValueError("expected a binary reduction")
            from ._reductions import accumulator_dtype

            dt = accumulator_dtype(self, descriptor(inputs[1]), inputs[0])
            return dt, dt, dt
        strong = [
            0
            if x is int
            else 0.0
            if x is float
            else 0j
            if x is complex
            else descriptor(x)
            for x in inputs
        ]
        common = result_type(*strong)
        requested = None if signature is None else signature[-1]
        calc, results = loop_types(
            self.__name__, [descriptor(x) for x in inputs], common, requested
        )
        for t, out in zip(results, dtypes[self.nin :], strict=True):
            if out is not None and not can_cast(t, out, casting):
                raise TypeError("invalid output cast")
        return (calc,) * self.nin + results

    def __call__(
        self,
        *args,
        out=None,
        where=True,
        casting="same_kind",
        dtype=None,
        order="K",
        subok=True,
        signature=None,
    ):
        from ._array import asarray, ndarray

        name = self.__name__
        if not self.nin <= len(args) <= self.nargs:
            raise TypeError(f"{name} expects {self.nin} inputs")
        if len(args) > self.nin:
            if out is not None:
                raise TypeError("out was specified twice")
            out = args[self.nin :] + (None,) * (self.nargs - len(args))
            args = args[: self.nin]
        options = {}
        for key, value, default in (
            ("out", out, None),
            ("where", where, True),
            ("casting", casting, "same_kind"),
            ("dtype", dtype, None),
            ("order", order, "K"),
            ("subok", subok, True),
            ("signature", signature, None),
        ):
            if value is not default:
                options[key] = value
        overridden = _override(self, "__call__", args, options)
        if overridden is not _MISSING:
            return overridden
        outputs = output_tuple(out, self.nout)
        if order not in ("K", "C", "A"):
            raise NotImplementedError("Fortran-order output is unavailable")
        if signature is not None:
            if dtype is not None:
                raise TypeError("cannot specify dtype and signature together")
            dtype = signature[-1]
        arrays, common = _operands(args)
        if self._function is not None:
            dt = descriptor(object)
            types = (dt,) * self.nout
        else:
            inputs = [
                common if type(v) in (int, bool) and common.kind in "biu" else a.dtype
                for v, a in zip(args, arrays, strict=True)
            ]
            try:
                dt, types = loop_types(name, inputs, common, dtype)
            except TypeError:
                if name in ("gcd", "lcm", "positive", "sign"):
                    raise _UFuncNoLoopError(self, inputs + [None] * self.nout) from None
                raise
            _inputs(name, args, arrays, dt, casting)
        for index, (t, o) in enumerate(zip(types, outputs, strict=True)):
            if o is not None and not can_cast(t, o.dtype, casting):
                raise _UFuncOutputCastingError(self, casting, t, o.dtype, index)
        if name in MATRIX:
            if where is not True:
                raise TypeError("generalized ufunc does not accept where")
            return finish(_matrix(name, arrays[0], arrays[1], dt), outputs[0])
        shape = ()
        for a in arrays + outputs:
            if a is not None:
                shape = broadcast_shape(shape, a.shape)
        mask = None
        if where is not True:
            w = asarray(where)
            if isinstance(where, ndarray) and w.dtype.kind != "b":
                raise TypeError("where array must be boolean")
            shape = broadcast_shape(shape, w.shape)
            ws = broadcast_strides(w.shape, w._strides, shape)
            mask = [bool(w._data[j]) for j in offsets(shape, ws, w._offset)]
        for o in outputs:
            if o is not None and o.shape != shape:
                raise ValueError("output shape cannot be broadcast")
        # Compute before scattering. Every output or mask may alias any input.
        temps = [ndarray(shape, t) for t in types]
        streams = [
            offsets(shape, broadcast_strides(a.shape, a._strides, shape), a._offset)
            for a in arrays
        ]
        flags = set()
        for k in range(temps[0].size):
            positions = [next(st) for st in streams]
            if mask is not None and not mask[k]:
                continue
            values = [
                _cast(a._data[positions[i]], a.dtype, dt, name, i)
                for i, a in enumerate(arrays)
            ]
            value = _run(self, values, dt, flags)
            if dt.kind in "fc" and name in (
                "add",
                "subtract",
                "multiply",
                "divide",
                "square",
                "power",
                "exp",
                "exp2",
                "expm1",
                "sinh",
                "cosh",
            ):
                if all(v == v and abs(v) != float("inf") for v in values):
                    if value != value:
                        flags.add("invalid")
                    elif abs(value) == float("inf") and "divide" not in flags:
                        flags.add("over")
                    elif (
                        not value
                        and name in ("exp", "exp2", "multiply", "divide", "square")
                        and all(values)
                    ):
                        flags.add("under")
            parts = (value,) if self.nout == 1 else value
            for t, v in zip(temps, parts, strict=True):
                t._data[k] = _store(v, t.dtype, flags)
        report(flags, name)
        values = tuple(finish(t, o, mask) for t, o in zip(temps, outputs, strict=True))
        return values[0] if self.nout == 1 else values

    def reduce(
        self,
        array,
        axis=0,
        dtype=None,
        out=None,
        keepdims=False,
        initial=_MISSING,
        where=True,
    ):
        from ._reductions import reduce

        options = {}
        for key, value, default in (
            ("axis", axis, 0),
            ("dtype", dtype, None),
            ("out", out, None),
            ("keepdims", keepdims, False),
            ("initial", initial, _MISSING),
            ("where", where, True),
        ):
            if value is not default:
                options[key] = value
        overridden = _override(self, "reduce", (array,), options)
        if overridden is not _MISSING:
            return overridden
        return reduce(self, array, axis, dtype, out, keepdims, initial, where)

    def accumulate(self, array, axis=0, dtype=None, out=None):
        from ._reductions import scan

        return scan(self, array, axis, dtype, out, None)

    def reduceat(self, array, indices, axis=0, dtype=None, out=None):
        from ._reductions import scan

        return scan(self, array, axis, dtype, out, indices)

    def outer(self, a, b, **kwargs):
        from ._array import asarray

        if self.nin != 2 or self.signature:
            raise ValueError("outer requires a binary elementwise ufunc")
        left, right = asarray(a), asarray(b)
        return self(left.reshape(left.shape + (1,) * right.ndim), right, **kwargs)

    def at(self, a, indices, b=_MISSING):
        from ._array import asarray, ndarray

        if self.signature or self.nout != 1 or self.nin not in (1, 2):
            raise ValueError("unsupported ufunc for at")
        if not isinstance(a, ndarray) or (self.nin == 1) != (b is _MISSING):
            raise TypeError("invalid arguments to at")
        if a._data.readonly:
            raise ValueError("assignment destination is read-only")
        addresses = ndarray(a.shape, int)
        for i, j in enumerate(offsets(a.shape, a._strides, a._offset)):
            addresses._data[i] = j
        if isinstance(indices, (list, ndarray)):
            keys = asarray(indices)
            if keys.dtype.kind == "b":
                if keys.shape != a.shape:
                    raise IndexError("boolean index has the wrong shape")
                selected = asarray(
                    [
                        k
                        for k, use in zip(addresses.flat, keys.flat, strict=True)
                        if use
                    ],
                    int,
                )
            else:
                if keys.size and keys.dtype.kind not in "iu":
                    raise IndexError("expected integer indices")
                selected = asarray([addresses[int(k)] for k in keys.flat], int).reshape(
                    keys.shape + a.shape[1:]
                )
        elif isinstance(indices, tuple) and any(
            isinstance(k, (list, ndarray)) for k in indices
        ):
            keys = [asarray(k) for k in indices]
            shape = ()
            for k in keys:
                shape = broadcast_shape(shape, k.shape)
            streams = [
                offsets(shape, broadcast_strides(k.shape, k._strides, shape), k._offset)
                for k in keys
            ]
            selected = asarray(
                [
                    addresses[
                        tuple(
                            k._data[next(st)]
                            for k, st in zip(keys, streams, strict=True)
                        )
                    ]
                    for _ in offsets(shape, (0,) * len(shape), 0)
                ],
                int,
            ).reshape(shape + a.shape[len(keys) :])
        else:
            selected = asarray(addresses[indices])
        if b is not _MISSING:
            source = asarray(b)
            steps = broadcast_strides(source.shape, source._strides, selected.shape)
            values = [
                source._scalar(j)
                for j in offsets(selected.shape, steps, source._offset)
            ]
        for i, index in enumerate(selected.flat):
            x = a._scalar(index)
            v = self(x) if self.nin == 1 else self(x, values[i])
            a._data[index] = a.dtype.convert(v, casting=True)


def frompyfunc(func, nin, nout, *, identity=None):
    if not callable(func) or nin < 1 or nout < 1:
        raise ValueError("a callable and positive input/output counts are required")
    return ufunc(
        getattr(func, "__name__", "?") + " (vectorized)", nin, identity, nout, func
    )
