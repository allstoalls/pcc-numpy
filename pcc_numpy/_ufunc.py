"""Broadcast iteration, output validation and the ufunc protocol."""

from ._core._exceptions import _UFuncNoLoopError, _UFuncOutputCastingError
from ._dtype import can_cast, result_type
from ._dtype import dtype as descriptor
from ._errors import report
from ._globals import _signature_descriptor
from ._layout import broadcast_shape, broadcast_strides, elementwise_strides, offsets
from ._loops import COMPARISONS, LOGICAL, MATRIX, comparable, compute, loop_types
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
        if n != 1:
            raise TypeError("out must be a tuple for multiple outputs")
        out = (out,)
    if len(out) != n:
        raise ValueError("incorrect number of outputs")
    for target in out:
        if target is Ellipsis:
            raise TypeError(
                "must use `...` as `out=...` and not per-operand/in a tuple"
            )
        if target is not None:
            if not isinstance(target, ndarray):
                raise TypeError("out must contain arrays")
            if target._storage.readonly:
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
        reads = offsets(result.shape, result._strides, result._offset)
        writes = offsets(out.shape, out._strides, out._offset)
        for use, i, j in zip(mask, reads, writes, strict=True):
            if use:
                out._storage[j] = out.dtype.convert(result._storage[i], casting=True)
    return out


def _matrix(name, a, b, dt, out=None):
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
    if (
        name == "matmul"
        and a.ndim == b.ndim == 2
        and depth == 2
        and rows
        and cols
        and a.dtype.char == dt.char == "d"
        and a._storage.typed is not None
        and result._storage.typed is not None
        and b.dtype.kind in "biuf"
    ):
        # For a two-component linear transform, load the coefficients
        # once per output column, including for transposed input views.
        left = a._storage.typed
        target = result._storage.typed
        dx = a._strides[1]
        for j in range(cols):
            v = b._offset + j * db
            x = dt.convert(b._storage[v], casting=True)
            y = dt.convert(b._storage[v + step], casting=True)
            u = a._offset
            for k in range(j, rows * cols, cols):
                target[k] = (0.0 + left[u] * x) + left[u + dx] * y
                u += da
        return result
    if (
        name == "matmul"
        and dt.char == "d"
        and a.dtype.kind in "iuf"
        and b.dtype.kind in "iuf"
        and a._storage.typed is not None
        and b._storage.typed is not None
        and result._storage.typed is not None
    ):
        left, right, target = a._storage.typed, b._storage.typed, result._storage.typed
        dest = 0
        last_q = None
        dx = a._strides[-1]
        for p, q in zip(
            offsets(batch, sa, a._offset), offsets(batch, sb, b._offset), strict=True
        ):
            # All batches can share a broadcast right-hand matrix.
            if q != last_q:
                columns = [
                    [float(right[q + j * db + k * step]) for k in range(depth)]
                    for j in range(cols)
                ]
                last_q = q
            for i in range(rows):
                start = p + i * da
                for column in columns:
                    value = 0.0
                    pos = start
                    for x in column:
                        value += left[pos] * x
                        pos += dx
                    target[dest] = value
                    dest += 1
        return result
    # With independent object buffers each completed dot product is
    # visible even if a subsequent Python multiplication raises.
    direct = (
        dt.kind == "O"
        and type(out) is ndarray
        and out.dtype == dt
        and not out._storage.readonly
        and out.shape == result.shape
        and all(out._storage.raw is not src._storage.raw for src in (a, b))
    )
    if direct:
        result = out
    positions = offsets(result.shape, result._strides, result._offset)
    for p, q in zip(
        offsets(batch, sa, a._offset), offsets(batch, sb, b._offset), strict=True
    ):
        for i in range(rows):
            for j in range(cols):
                u = p + i * da
                v = q + j * db
                total = 0
                for _ in range(depth):
                    x = dt.convert(a._storage[u], casting=True)
                    if name in ("vecdot", "vecmat") and dt.kind in "cO":
                        x = x.conjugate()
                    product = x * dt.convert(b._storage[v], casting=True)
                    if dt.kind == "c" and dt.itemsize == 8:
                        product = dt.convert(product, casting=True)
                        total = dt.convert(total + product, casting=True)
                    elif dt.kind == "O":
                        total = product if _ == 0 else total + product
                    else:
                        total += product
                    u += a._strides[-1]
                    v += step
                result._storage[next(positions)] = dt.convert(total, casting=True)
    return result


def _operands(args):
    from ._array import asarray

    arrays = tuple(asarray(x) for x in args)
    if all(type(x) in (int, bool) for x in args):
        # Scalar-only ufuncs must account for values beyond intp. The
        # public result_type API resolves untyped integers independently.
        return arrays, result_type(*arrays)
    sources = [
        x if type(x) in (bool, int, float, complex) else a
        for x, a in zip(args, arrays, strict=True)
    ]
    return arrays, result_type(*sources)


def _loop_dtype(spec):
    if isinstance(spec, type) and issubclass(spec, descriptor):
        spec = spec.type if spec._parametric and spec._legacy else spec()
    dt = descriptor(spec)
    if not dt.isnative or (dt.kind in "mM" and dt.unit != "generic"):
        raise TypeError(
            "The `dtype` and `signature` arguments to ufuncs only select the general dtype, not its byte order or time unit"
        )
    return dt


def _signature_dtype(f, signature):
    if isinstance(signature, bytes):
        signature = signature.decode("utf-8")
    if isinstance(signature, str):
        if len(signature) == 1:
            raise TypeError("use dtype for a single type")
        inputs, sep, outputs = signature.partition("->")
        if not sep or len(inputs) != f.nin or len(outputs) != f.nout:
            raise ValueError("invalid ufunc type signature")
        signature = tuple(inputs + outputs)
        try:
            for code in signature:
                descriptor(code)
        except TypeError as exc:
            raise ValueError("invalid ufunc type signature") from exc
    if not isinstance(signature, tuple):
        raise TypeError("the signature object to ufunc must be a string or tuple")
    if len(signature) == 1:
        raise TypeError("use dtype for a single type")
    if len(signature) != f.nargs:
        raise ValueError(f"expected {f.nargs} types for ufunc {f.__name__}")
    known = [_loop_dtype(x) if x is not None else None for x in signature]
    selected = [x for x in known if x is not None]
    if not selected:
        return None, None
    name = f.__name__
    if name in LOGICAL:
        if len({x.kind for x in selected}) != 1 or selected[0].kind not in "bO":
            raise TypeError("no matching logical loop")
    elif name not in COMPARISONS and name not in ("ldexp", "frexp", "modf"):
        if any(x != selected[0] for x in selected[1:]) and not any(
            x.kind in "STU" for x in selected
        ):
            raise TypeError(f"no matching loop for {name}")
        if any(getattr(x.type, "_object_scalar", False) for x in selected):
            raise TypeError(f"no matching custom loop for {name}")
    dtype = known[-1] if name in COMPARISONS else selected[0]
    return signature, dtype


def _inputs(name, args, arrays, dt, casting):
    if dt.kind in "mM":
        return
    for index, (value, a) in enumerate(zip(args, arrays, strict=True)):
        if name == "ldexp" and index == 1 or name in LOGICAL and casting == "same_kind":
            continue
        if type(value) in (int, float, complex, bool):
            if (
                type(value) is int
                and dt.kind in "fc"
                and casting in ("same_kind", "unsafe")
            ):
                # A weak Python integer enters complex loops through the
                # Python complex conversion, including clongdouble loops.
                if dt.kind == "c":
                    complex(value)
                continue
            if type(value) is int and dt.kind in "iu":
                # A weak integer fits the destination by value, even for unsigned loops.
                if name not in COMPARISONS:
                    dt.convert(value)
                continue
            if (
                casting in ("safe", "same_kind", "equiv", "no")
                and dt.kind != "O"
                and not can_cast(a.dtype, dt, casting)
            ):
                raise TypeError("invalid input cast")
        elif dt.kind not in "mM" and not can_cast(a.dtype, dt, casting):
            raise TypeError(f"cannot cast input from {a.dtype} to {dt}")


def _cast(x, source, dt, name, index):
    if source.kind in "mM" and dt.kind in "mM":
        return rescale(x, source.unit, dt.unit, source.kind == "M")
    if dt.kind in "mM":
        return x
    if dt.kind == "O" and source.kind in "mM":
        from ._time import as_python

        return as_python(x, source.unit, source.kind == "M")
    if name in ("equal", "not_equal") and source.kind == "S" and dt.kind == "U":
        # Byte strings and Unicode have distinct equality domains.
        return x
    if (name == "ldexp" and index == 1) or (
        name in COMPARISONS
        and (source.kind in "iu" or type(x) is int)
        and dt.kind in "iu"
    ):
        return x
    if source.kind == "f" and dt.kind in "iu" and not -float("inf") < x < float("inf"):
        report({"invalid"}, name)
        return (
            -(1 << (8 * dt.itemsize - 1)) if dt.kind == "i" and dt.itemsize >= 4 else 0
        )
    try:
        return dt.convert(x, casting=True)
    except OverflowError:
        if dt.char != "g" or not isinstance(x, int):
            raise
        return float("-inf") if x < 0 else float("inf")


def _run(f, values, dt, flags):
    if f._function is not None:
        return f._function(*values)
    return compute(
        f.__name__, values[0], values[1] if len(values) > 1 else None, dt, flags
    )


def _store(value, dt, flags):
    v = dt.convert(value, casting=True)
    if dt.kind == "c" and dt.itemsize == 8:
        for src, dst in ((value.real, v.real), (value.imag, v.imag)):
            if abs(dst) == float("inf") and abs(src) != float("inf"):
                flags.add("over")
            elif dst != src and abs(dst) < 2**-126:
                flags.add("under")
    if dt.kind == "f" and value != 0:
        if abs(v) == float("inf") and abs(value) != float("inf"):
            flags.add("over")
        elif not v or (
            dt.itemsize in (2, 4)
            and v != value
            and abs(v) < (2**-14 if dt.itemsize == 2 else 2**-126)
        ):
            flags.add("under")
    return v


def _packed_loop(name, arrays, target, flags):
    """Compute native strided operands into a separate, contiguous result."""
    from itertools import repeat

    if not target.ndim or not target.flags.c_contiguous:
        return False
    dt = target.dtype
    if any(a.dtype != dt for a in arrays):
        return False
    count = target.size
    if not count:
        return True

    def stream(a, component=None):
        data = a._storage
        if component is None:
            values = data.typed
            start = a._offset
            unit = 1
        else:
            values = data.components
            start = 2 * a._offset + component
            unit = 2
        if a.size == 1:
            return repeat(values[start], count)
        if a.ndim == 1:
            step = unit * a._strides[0]
            return values[start::step][:count] if step else repeat(values[start], count)
        if a.flags.c_contiguous:
            return values[start::unit][:count]
        return (
            values[unit * j + (component or 0)]
            for j in offsets(a.shape, a._strides, a._offset)
        )

    if any(a.size != 1 and a.shape != target.shape for a in arrays):
        return False
    if dt.kind == "c":
        if target._storage.components is None or any(
            a._storage.components is None for a in arrays
        ):
            return False
    elif target._storage.typed is None or any(a._storage.typed is None for a in arrays):
        return False

    out = target._storage.typed
    if dt.kind in "iu":
        bits = dt.itemsize * 8
        mask = (1 << bits) - 1
        bias = (1 << (bits - 1)) if dt.kind == "i" else 0
        if name == "invert":
            for i, x in enumerate(stream(arrays[0])):
                out[i] = ~x if bias else x ^ mask
        elif name == "add":
            for i, (x, y) in enumerate(
                zip(stream(arrays[0]), stream(arrays[1]), strict=True)
            ):
                out[i] = ((x + y + bias) & mask) - bias
        else:
            return False
        return True
    if name != "add" or dt.kind not in "fc":
        return False

    # Real and imaginary components have the same precision and stride.
    infinity = float("inf")
    for component in (0, 1) if dt.kind == "c" else (None,):
        left, right = (stream(a, component) for a in arrays)
        dest = (
            target._storage.components[component::2] if component is not None else out
        )
        for i, (x, y) in enumerate(zip(left, right, strict=True)):
            z = x + y
            dest[i] = z
            if z != z:
                if x == x and y == y:
                    flags.add("invalid")
            elif abs(dest[i]) == infinity and abs(x) != infinity and abs(y) != infinity:
                flags.add("over")
    return True


def _contiguous_doubles(name, arrays, target, flags):
    """Evaluate native binary64 operands directly in a Python loop."""
    import operator
    from itertools import repeat

    if (
        not target.ndim
        or target.dtype.char != "d"
        or target._storage.typed is None
        or not target.flags.c_contiguous
    ):
        return False
    streams = []
    for a in arrays:
        if not a.ndim and a.dtype.kind in "biuf" and a.dtype.itemsize <= 8:
            streams.append(repeat(float(a._storage[a._offset]), target.size))
        elif (
            a.dtype.char == "d"
            and a._storage.typed is not None
            and a.shape == target.shape
            and a.flags.c_contiguous
        ):
            streams.append(a._storage.typed[a._offset : a._offset + a.size])
        else:
            return False
    op = {"add": operator.add, "subtract": operator.sub, "multiply": operator.mul}[name]
    output = target._storage.typed
    product = name == "multiply"
    infinity = float("inf")
    tiny = 2.0**-1022
    for i, (x, y) in enumerate(zip(*streams, strict=True)):
        z = op(x, y)
        output[i] = z
        if z != z:
            if x == x and y == y:
                flags.add("invalid")
        elif abs(z) == infinity:
            if abs(x) != infinity and abs(y) != infinity:
                flags.add("over")
        elif product and abs(z) < tiny and x and y:
            # Underflow requires inexact rounding. Exact subnormals are valid.
            if not z:
                flags.add("under")
            else:
                xn, xd = x.as_integer_ratio()
                yn, yd = y.as_integer_ratio()
                zn, zd = z.as_integer_ratio()
                if xn * yn * zd != zn * xd * yd:
                    flags.add("under")
    return True


def _wrap_output(owner, value, context, scalar):
    """Support legacy hooks without swallowing an exception from their body."""
    wrap = owner.__array_wrap__
    try:
        return wrap(value, context, scalar)
    except TypeError as error:
        import inspect
        import warnings

        try:
            sig = inspect.signature(wrap)
        except (ValueError, TypeError):
            raise error
        try:
            sig.bind(value, context, scalar)
        except TypeError:
            warnings.warn(
                "__array_wrap__ must accept context and return_scalar arguments",
                DeprecationWarning,
                stacklevel=4,
            )
            try:
                sig.bind(value, context)
            except TypeError:
                return wrap(value)
            return wrap(value, context)
        raise


def _override_candidates(operands, kwargs):
    from ._array import ndarray

    out = kwargs.get("out")
    targets = () if out is None else (out if isinstance(out, tuple) else (out,))
    candidates = []
    for value in operands + targets + (kwargs.get("where"),):
        typ = type(value)
        if typ in (ndarray, int, bool, float, complex, list, tuple, type(None)):
            continue
        handler = getattr(typ, "__array_ufunc__", _MISSING)
        if handler is _MISSING or handler is ndarray.__array_ufunc__:
            continue
        if handler is None:
            raise TypeError(f"operand '{typ.__name__}' does not support ufuncs")
        if any(type(v) is typ for v in candidates):
            continue
        pos = next(
            (i for i, v in enumerate(candidates) if issubclass(typ, type(v))),
            len(candidates),
        )
        candidates.insert(pos, value)
    return candidates


def _override(f, method, operands, kwargs):
    """Dispatch once per operand class, with subclasses before parents."""
    out = kwargs.get("out")
    nout = getattr(f, "nout", 1) if method in ("__call__", "outer") else 1
    if out is not None and out is not Ellipsis:
        if not isinstance(out, tuple):
            if nout != 1:
                raise TypeError("out must be a tuple for multiple outputs")
            out = (out,)
        if len(out) != nout:
            raise ValueError("incorrect number of outputs")
        if any(v is not None for v in out):
            kwargs["out"] = out
        else:
            kwargs.pop("out", None)
    elif out is None:
        kwargs.pop("out", None)
    candidates = _override_candidates(operands, kwargs)
    if not candidates:
        return _MISSING
    for value in candidates:
        result = value.__array_ufunc__(f, method, *operands, **kwargs)
        if result is not NotImplemented:
            return result
    from ._core._internal import array_ufunc_errmsg_formatter

    raise TypeError(array_ufunc_errmsg_formatter(None, f, method, *operands, **kwargs))


def _reduction_override(method):
    """Keep explicitly supplied defaults when dispatching reduction methods."""
    from functools import wraps
    from ._globals import _NoValue

    count = 2 if method.__name__ == "reduceat" else 1
    keys = ("axis", "dtype", "out", "keepdims", "initial", "where")
    if method.__name__ != "reduce":
        keys = keys[:3]

    @wraps(method)
    def check(self, *args, **kwargs):
        if len(args) > count + 2 and args[count + 2] is Ellipsis:
            raise TypeError("out=... is only allowed as a keyword argument.")
        if len(args) >= count:
            options = dict(kwargs)
            if len(args) > count + len(keys):
                raise TypeError("too many arguments")
            for key, value in zip(keys, args[count:]):
                if key in options:
                    raise TypeError(f"multiple values for {key}")
                options[key] = value
            if options.get("initial") is _NoValue:
                del options["initial"]
            result = _override(self, method.__name__, args[:count], options)
            if result is not _MISSING:
                return result
        return method(self, *args, **kwargs)

    return check


class _UfuncDoc:
    def __get__(self, obj, cls=None):
        if obj is None:
            return (
                "A scalar operation with dtype selection and strided array iteration."
            )
        from ._core._internal import _ufunc_doc_signature_formatter

        return _ufunc_doc_signature_formatter(obj)


class ufunc:
    __doc__ = _UfuncDoc()

    @property
    def identity(self):
        """Value used to start a reduction when no initial value is given.

        For addition the identity is zero and for multiplication it is one.
        Reducing an empty array with these functions returns their identity.
        Operations such as minimum have no identity and require an explicit
        initial value for an empty input.
        """
        return self._identity

    __signature__ = _signature_descriptor
    __slots__ = (
        "_identity",
        "__name__",
        "_reorderable",
        "_function",
        "nargs",
        "nin",
        "nout",
        "signature",
        "__dict__",
    )

    def __init__(
        self, name, nin, identity=None, nout=1, function=None, reorderable=False
    ):
        self.__name__ = self.__qualname__ = name
        self.__module__ = __package__
        self.nin = nin
        self.nout = nout
        self.nargs = nin + nout
        self._identity = identity
        self.signature = _SIGNATURES.get(name)
        self._function = function
        self._reorderable = reorderable or identity is not None

    def __reduce__(self):
        from . import _ops

        if getattr(_ops, self.__name__, None) is self:
            from ._io import _ufunc_reconstruct

            return _ufunc_reconstruct, ("numpy._core.umath", self.__name__)
        return self.__qualname__

    def __repr__(self):
        return f"<ufunc '{self.__name__}'>"

    @property
    def types(self):
        if self._function is not None:
            return ["O" * self.nin + "->" + "O" * self.nout]
        result = []
        for code in "?bBhHiIlLqQefdgFDG":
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
        if (
            self.nin == 1
            and self.nout == 1
            and self.__name__
            not in ("signbit", "isfinite", "isnan", "isinf", "spacing")
        ):
            result.append("O->O")
        return result

    @property
    def ntypes(self):
        return len(self.types)

    def _resolve_dtypes_and_context(self, dtypes, **kwargs):
        from ._ufunc_context import resolve

        return resolve(self, dtypes, **kwargs)

    def _get_strided_loop(self, call_info, /, *, fixed_strides=None):
        from ._ufunc_context import bind

        return bind(self, call_info, fixed_strides)

    def resolve_dtypes(
        self, dtypes, *, signature=None, casting="same_kind", reduction=False
    ):
        if not isinstance(dtypes, tuple) or len(dtypes) != self.nargs:
            raise TypeError("wrong number of dtypes")
        for i, dt in enumerate(dtypes):
            if dt is None and (i >= self.nin or (i == 0 and reduction)):
                continue
            if i < self.nin and (dt is float or dt is int or dt is complex):
                continue
            if not isinstance(dt, descriptor) or dt.subdtype is not None:
                raise TypeError(
                    "expected dtype descriptors or weak Python scalar types"
                )
        inputs = dtypes[: self.nin]
        if reduction:
            if self.nin != 2 or self.nout != 1:
                raise ValueError("expected a binary reduction")
            from ._reductions import accumulator_dtype

            if dtypes[-1] is not None:
                raise TypeError("output dtype must be None for a reduction")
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
        for source in inputs:
            if isinstance(source, descriptor) and not can_cast(source, calc, casting):
                raise TypeError("invalid input cast")
        for t, out in zip(results, dtypes[self.nin :], strict=True):
            if out is not None and not can_cast(t, out, casting):
                raise TypeError("invalid output cast")
        return (calc,) * self.nin + results

    def __call__(
        self,
        *args,
        out=_MISSING,
        where=True,
        casting="same_kind",
        dtype=None,
        order="K",
        subok=True,
        signature=None,
        sig=None,
        axis=_MISSING,
        axes=_MISSING,
        keepdims=_MISSING,
    ):
        from ._array import asarray, ndarray

        name = self.__name__
        if out is _MISSING:
            out = None
        elif out is None and self.nout > 1:
            raise TypeError("out must be a tuple for multiple outputs")
        if not self.nin <= len(args) <= self.nargs:
            verb = "was" if len(args) == 1 else "were"
            raise TypeError(
                f"{name}() takes from {self.nin} to {self.nargs} positional arguments but {len(args)} {verb} given"
            )
        if len(args) > self.nin:
            if name in ("maximum", "minimum"):
                import warnings

                warnings.warn(
                    "Passing more than 2 positional arguments to np.maximum and np.minimum is deprecated. Pass out by keyword.",
                    DeprecationWarning,
                    stacklevel=2,
                )
            if any(v is Ellipsis for v in args[self.nin :]):
                raise TypeError("out=... is only allowed as a keyword argument.")
            if out is not None:
                raise TypeError("out was specified twice")
            out = args[self.nin :] + (None,) * (self.nargs - len(args))
            args = args[: self.nin]
        if sig is not None:
            if signature is not None:
                raise TypeError("cannot specify both sig and signature")
            signature = sig
        options = {}
        for key, value, default in (
            ("out", out, None),
            ("where", where, True),
            ("casting", casting, "same_kind"),
            ("dtype", dtype, None),
            ("order", order, "K"),
            ("subok", subok, True),
            ("signature", signature, None),
            ("axis", axis, _MISSING),
            ("axes", axes, _MISSING),
            ("keepdims", keepdims, _MISSING),
        ):
            if value is not default:
                options[key] = value
        overridden = _override(self, "__call__", args, options)
        if overridden is not _MISSING:
            return overridden
        if (
            name != "vecdot"
            and (axis is not _MISSING or keepdims is not _MISSING)
            or axes is not _MISSING
            and name not in MATRIX
        ):
            raise TypeError(f"{name} does not support the requested core axes")
        if keepdims is not _MISSING and not isinstance(keepdims, bool):
            raise TypeError("keepdims must be a boolean")
        keep_array = out is Ellipsis
        outputs = output_tuple(None if keep_array else out, self.nout)
        if order not in ("K", "C", "A"):
            raise NotImplementedError("Fortran-order output is unavailable")
        if signature is not None:
            if dtype is not None:
                raise TypeError("cannot specify dtype and signature together")
            signature, dtype = _signature_dtype(self, signature)
        elif dtype is not None:
            dtype = _loop_dtype(dtype)
        if where is not True and out is None:
            import warnings

            warnings.warn(
                "'where' used without 'out', expect uninitialized memory in output",
                UserWarning,
                stacklevel=2,
            )
        if (
            self.nin == 2
            and name in ("multiply", "add", *COMPARISONS)
            and any(
                isinstance(v, (str, bytes))
                or getattr(getattr(v, "dtype", None), "kind", None) in ("S", "T", "U")
                for v in args
            )
        ):
            arrays = tuple(asarray(v) for v in args)
            kinds = {a.dtype.kind for a in arrays}
            if (
                name in COMPARISONS
                and kinds in ({"U"}, {"S"})
                and dtype is None
                and where is True
                and outputs[0] is None
                and all(type(a) is ndarray and a.ndim == 1 for a in arrays)
                and arrays[0].shape == arrays[1].shape
                and casting == "same_kind"
            ):
                import operator

                operation = {
                    "equal": operator.eq,
                    "not_equal": operator.ne,
                    "greater": operator.gt,
                    "greater_equal": operator.ge,
                    "less": operator.lt,
                    "less_equal": operator.le,
                }[name]
                result = ndarray(arrays[0].shape, bool)
                result._storage.raw[:] = bytes(
                    map(operation, arrays[0].tolist(), arrays[1].tolist())
                )
                return result
            if name == "multiply" and "O" not in kinds:
                from .strings import _repeat

                if not kinds.intersection("iu"):
                    raise _UFuncNoLoopError(self, [a.dtype for a in arrays] + [None])
                a, b = arrays
                if a.dtype.kind in "iu":
                    a, b = b, a
                if a.dtype.kind in "SU" and outputs[0] is None:
                    raise TypeError(
                        "The 'out' kwarg is necessary when using the string multiply ufunc directly. Use numpy.strings.multiply to multiply strings without specifying 'out'."
                    )
                return _repeat(a, b, outputs[0], where, casting)
            if name in COMPARISONS and kinds == {"S", "U"}:
                if not signature:
                    raise _UFuncNoLoopError(self, [a.dtype for a in arrays] + [None])
                arrays = tuple(a.astype(signature[i]) for i, a in enumerate(arrays))
            if name == "add" and signature and "T" in kinds and "U" in signature[:2]:
                if signature[:2] == ("U", "U"):
                    raise TypeError(
                        "cannot cast dtype to a string of unspecified length"
                    )
                raise _UFuncNoLoopError(self, [a.dtype for a in arrays] + [None])
            if name == "add" and (
                kinds == {"U", "S"}
                or not kinds <= {"S", "U", "T", "O"}
                or signature
                and descriptor(signature[-1]).kind == "T"
                and "T" not in kinds
            ):
                raise _UFuncNoLoopError(self, [a.dtype for a in arrays] + [None])
            common = result_type(*arrays)
        elif any(
            getattr(getattr(v, "dtype", None), "kind", None) in ("m", "M") for v in args
        ):
            arrays = tuple(asarray(v) for v in args)
            times = [a.dtype for a in arrays if a.dtype.kind in "mM"]
            common = (
                descriptor(object)
                if any(a.dtype.kind == "O" for a in arrays)
                else result_type(*times)
            )
        elif name in LOGICAL:
            arrays = tuple(asarray(v) for v in args)
            common = descriptor(
                object if any(a.dtype.kind == "O" for a in arrays) else bool
            )
        elif dtype is not None and name not in COMPARISONS:
            arrays = tuple(asarray(v) for v in args)
            common = descriptor(dtype)
            for i, a in enumerate(arrays):
                if a.dtype.fields is not None and not can_cast(
                    a.dtype, common, casting
                ):
                    from ._core._exceptions import _UFuncInputCastingError

                    raise _UFuncInputCastingError(self, casting, a.dtype, common, i)
        else:
            arrays, common = _operands(args)
        if (
            dtype is not None
            and common.kind in "Mm"
            and descriptor(dtype).kind == common.kind
        ):
            dtype = common.newbyteorder("=")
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
                if (name in COMPARISONS and not comparable(*inputs)) or name in (
                    "gcd",
                    "lcm",
                    "positive",
                    "sign",
                ):
                    raise _UFuncNoLoopError(self, inputs + [None] * self.nout) from None
                raise
            _inputs(name, args, arrays, dt, casting)
            if (
                name in ("gcd", "lcm")
                and dtype is None
                and all(type(v) is int for v in args)
                and dt.kind == "O"
            ):
                raise OverflowError("Python integer out of bounds for int64")
            if (
                name in COMPARISONS
                and dt.kind == "f"
                and all(a.dtype.kind in "iu" for a in arrays)
            ):
                # Mixed signed/unsigned int64 compares must not lose low bits
                # to the binary64 dtype used for ordinary arithmetic.
                dt = descriptor(object)
        for index, (t, o) in enumerate(zip(types, outputs, strict=True)):
            if o is not None and not can_cast(t, o.dtype, casting):
                raise _UFuncOutputCastingError(self, casting, t, o.dtype, index)
        from ._scalars import generic as np_generic

        candidates = [
            a
            for a in args
            if type(a) is not ndarray
            and hasattr(a, "__array_wrap__")
            and not isinstance(a, (np_generic, type))
        ]
        owner = (
            max(
                candidates,
                key=lambda x: getattr(x, "__array_priority__", 0),
                default=None,
            )
            if subok
            else None
        )

        def wrap(t, o, i):
            if keep_array and owner is None:
                return t
            if o is not None and type(o).__array_wrap__ is not ndarray.__array_wrap__:
                finish(t, asarray(o), mask)
                return _wrap_output(o, o, (self, args + outputs, i), False)
            if o is not None or owner is None:
                return finish(t, o, mask)
            return _wrap_output(
                owner, t, (self, args, i), not t.ndim and not keep_array
            )

        mask = None
        if name in MATRIX:
            if where is not True:
                raise TypeError("generalized ufunc does not accept where")
            from ._gufunc import prepare

            widths = {
                "vecdot": (1, 1),
                "matvec": (2, 1),
                "vecmat": (1, 2),
                "matmul": tuple(min(2, a.ndim) for a in arrays),
            }[name]
            output_rank = sum(widths) - 2
            operands, restore = prepare(
                arrays,
                widths,
                output_rank,
                axis=None if axis is _MISSING else axis,
                axes=None if axes is _MISSING else axes,
                keepdims=keepdims is True,
            )
            dest = outputs[0]
            direct = dest if axes is _MISSING and keepdims is not True else None
            result = restore(_matrix(name, *operands, dt, direct))
            if result is dest:
                return dest
            if dest is not None and dest.shape != result.shape:
                if (
                    output_rank
                    and dest.shape[-output_rank:] != result.shape[-output_rank:]
                ):
                    raise ValueError("output core dimensions do not match")
                from ._selection import broadcast_to

                try:
                    result = broadcast_to(result, dest.shape)
                except ValueError as exc:
                    raise ValueError("non-broadcastable output operand") from exc
            return wrap(result, dest, 0)
        shape = ()
        for a in arrays + outputs:
            if a is not None:
                shape = broadcast_shape(shape, a.shape)
        if where is not True:
            w = asarray(where)
            if isinstance(where, ndarray) and w.dtype.kind != "b":
                raise TypeError("where array must be boolean")
            shape = broadcast_shape(shape, w.shape)
            ws = broadcast_strides(w.shape, w._strides, shape)
            mask = [bool(w._storage[j]) for j in offsets(shape, ws, w._offset)]
        for o in outputs:
            if o is not None and o.shape != shape:
                raise ValueError("non-broadcastable output operand")
        # Compute before scattering. Every output or mask may alias any input.
        temps = [ndarray(shape, t) for t in types]
        layouts = [broadcast_strides(a.shape, a._strides, shape) for a in arrays]
        if self.nout == 0:
            streams = [offsets(shape, s, a._offset) for a, s in zip(arrays, layouts)]
            for k, row in enumerate(zip(*streams)):
                if mask is None or mask[k]:
                    self._function(*(a._storage[i] for a, i in zip(arrays, row)))
            return ()
        if order == "K" and len(shape) > 1:
            steps = elementwise_strides(shape, layouts)
            for t in temps:
                t._strides = steps
        if (
            name == "invert"
            and dt.kind == "b"
            and arrays[0].dtype.kind == "b"
            and where is True
            and arrays[0]._storage.typed is not None
            and arrays[0].flags.c_contiguous
            and temps[0].flags.c_contiguous
            and shape == arrays[0].shape
        ):
            a = arrays[0]
            raw = a._storage.raw[a._offset : a._offset + a.size]
            temps[0]._storage.raw[:] = bytes(not v for v in raw)
            return wrap(temps[0], outputs[0], 0)
        results = temps
        if dt.kind == "\0":
            # The product carries the product of the scales. Addition and
            # hypot need both inputs in the same units before the double loop.
            arrays = tuple(
                (a if name == "multiply" or a.dtype == dt else a.astype(dt)).view(float)
                for a in arrays
            )
            layouts = [broadcast_strides(a.shape, a._strides, shape) for a in arrays]
            dt = descriptor(float)
            temps = [t.view(float) for t in results]
        streams = [
            offsets(shape, strides, a._offset)
            for a, strides in zip(arrays, layouts, strict=True)
        ]
        flags = set()
        scalar_integer = (
            dt.kind in "iu"
            and not shape
            and not any(isinstance(arg, ndarray) for arg in args)
            and name in ("add", "subtract", "multiply", "negative", "absolute")
        )
        if dt.kind in "fc":
            for arg in args:
                if type(arg) not in (int, float, complex):
                    continue
                try:
                    converted = dt.convert(arg, casting=True)
                except OverflowError:
                    if dt.char != "g":
                        raise
                    converted = float("-inf") if arg < 0 else float("inf")
                if abs(converted) == float("inf") and abs(arg) != float("inf"):
                    flags.add("over")
        if (
            self._function is None
            and mask is None
            and dt.char == "d"
            and name in ("add", "subtract", "multiply")
            and _contiguous_doubles(name, arrays, results[0], flags)
        ):
            report(flags, name)
            return wrap(results[0], outputs[0], 0)
        if (
            self._function is None
            and mask is None
            and name in ("invert", "add")
            and dt == results[0].dtype
            and _packed_loop(name, arrays, results[0], flags)
        ):
            report(flags, name)
            return wrap(results[0], outputs[0], 0)
        for k, dest in enumerate(offsets(shape, temps[0]._strides, 0)):
            positions = [next(st) for st in streams]
            if mask is not None and not mask[k]:
                continue
            values = [
                _cast(a._storage[positions[i]], a.dtype, dt, name, i)
                for i, a in enumerate(arrays)
            ]
            if dt.kind == "m" and name in (
                "divide",
                "floor_divide",
                "remainder",
                "divmod",
                "multiply",
            ):
                from ._time import interval_math

                value = interval_math(
                    name, *values, "".join(t.kind for t in inputs), flags
                )
            else:
                value = _run(self, values, dt, flags)
            if scalar_integer and dt.convert(value, casting=True) != value:
                flags.add("over")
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
                t._storage[dest] = _store(v, t.dtype, flags)
        report(flags, name)
        values = tuple(
            wrap(t, o, i) for i, (t, o) in enumerate(zip(results, outputs, strict=True))
        )
        return values[0] if self.nout == 1 else values

    @_reduction_override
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

        return reduce(self, array, axis, dtype, out, keepdims, initial, where)

    @_reduction_override
    def accumulate(self, array, axis=0, dtype=None, out=None):
        from ._reductions import scan

        return scan(self, array, axis, dtype, out, None)

    @_reduction_override
    def reduceat(self, array, indices, axis=0, dtype=None, out=None):
        from ._reductions import scan

        return scan(self, array, axis, dtype, out, indices)

    def outer(self, a, b, **kwargs):

        if self.nin != 2 or self.signature:
            raise ValueError("outer requires a binary elementwise ufunc")
        from ._classes import matrix

        if isinstance(a, matrix) or isinstance(b, matrix):
            raise TypeError("matrix operands are not supported by ufunc.outer")
        if "sig" in kwargs and "signature" in kwargs:
            raise TypeError("cannot specify both sig and signature")
        result = _override(self, "outer", (a, b), dict(kwargs))
        if result is not _MISSING:
            return result
        from ._construction import asanyarray

        left, right = asanyarray(a), asanyarray(b)
        shape = left.shape + (1,) * right.ndim
        extended = left.reshape(shape)
        if extended.shape != shape:
            raise TypeError("subclass changed the shape of the outer product")
        return self(extended, right, **kwargs)

    def at(self, a, indices, b=_MISSING):
        from ._array import asarray, ndarray

        args = (a, indices) if b is _MISSING else (a, indices, b)
        overridden = _override(self, "at", args, {})
        if overridden is not _MISSING:
            return overridden
        if self.signature:
            raise TypeError("at is not supported for generalized ufuncs")
        if self.nout != 1 or self.nin not in (1, 2):
            raise ValueError("unsupported ufunc for at")
        if not isinstance(a, ndarray):
            raise TypeError("first operand of at must be an array")
        if (self.nin == 1) != (b is _MISSING):
            raise ValueError("invalid number of operands for at")
        if a._storage.readonly:
            raise ValueError("assignment destination is read-only")
        from ._advanced import indexed_positions

        shape, targets = indexed_positions(a, indices)
        if b is not _MISSING:
            source = asarray(b)
            steps = broadcast_strides(source.shape, source._strides, shape)
            values = [source._scalar(j) for j in offsets(shape, steps, source._offset)]
        for i, index in enumerate(targets):
            x = a._scalar(index)
            v = self(x) if self.nin == 1 else self(x, values[i])
            a._storage[index] = a.dtype.convert(v, casting=True)


def frompyfunc(func, nin, nout, *, identity=_MISSING):
    if not callable(func) or nin < 1 or nout < 0 or nin + nout > 64:
        raise ValueError(
            "expected a callable, at least one input, and at most 64 operands"
        )
    return ufunc(
        getattr(func, "__name__", "?") + " (vectorized)",
        nin,
        None if identity is _MISSING else identity,
        nout,
        func,
        reorderable=identity is not _MISSING,
    )
