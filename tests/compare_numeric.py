"""Compare numeric surfaces on deterministic inputs with a separate NumPy wheel."""

import unittest
import warnings
from itertools import product

import numpy as ref

import pcc_numpy as np

CODES = "?bBhHiIlLefdFD"
REDUCTIONS = """sum prod all any max min amin amax argmin argmax ptp count_nonzero
cumsum cumprod cumulative_sum cumulative_prod mean var std nanmean nanvar nanstd
nansum nanmin nanmax nanprod nancumsum nancumprod nanargmin nanargmax median
nanmedian average""".split()


def elementwise(xp, name, code):
    f = getattr(xp, name)
    if name == "isnat":
        return f(xp.array(["2020-01-01", "NaT"], dtype="M8[D]"))
    a = xp.array([[1, 2], [3, 4]], code)
    if code in "efdFD":
        a = xp.array([[0.25, 0.5], [0.75, 0.875]], code)
    if code in "FD":
        a = a + 0.25j
    if name in ("arccosh", "log", "log10", "log2", "reciprocal") and code in "efd":
        a = a + 1
    b = xp.array([[1, 2], [2, 1]], "i" if name == "ldexp" else code)
    if name in ("matvec", "vecmat", "vecdot"):
        if name != "matvec":
            a = a[0]
        if name != "vecmat":
            b = b[0]
    return f(*(a, b)[: f.nin])


def reduction(xp, name, code, axis):
    a = xp.array([[1, 2, 3], [4, 5, 0]], code)[:, ::-1]
    if code in "FD":
        a[0, 1] = 1 + 2j
    if name.startswith("nan") and code in "efdFD":
        a[0, 0] = float("nan")
    return getattr(xp, name)(a, axis=axis)


class NumericComparison(unittest.TestCase):
    def test_object_nan_extrema_and_float_power(self):
        def observe(xp):
            a = xp.array([[1, 2], [xp.nan, 3], [xp.nan, xp.nan]], dtype=object)
            z = xp.ones(2, dtype=xp.clongdouble)
            return (
                xp.nanmin(a, axis=0).tolist(),
                xp.nanmax(a, axis=0).tolist(),
                xp.float_power(z, z).dtype.char,
            )

        self.assertEqual(observe(np), observe(ref))

    def test_umath_integer_and_complex_boundaries(self):
        for dtype in ("b", "h", "i", "l"):
            for op in ("floor_divide", "remainder"):

                def observe(xp):
                    with xp.errstate(all="ignore"):
                        a = xp.array([xp.iinfo(dtype).min, 1, -5], dtype)
                        return getattr(xp, op)(a, -1).tolist()

                self.assertEqual(observe(np), observe(ref))
        z = [
            1 + 1e-12j,
            complex(-2, -0.0),
            complex(-2, 0.0),
            complex(2, -0.0),
            2j,
            1e-5 + 1e-5j,
        ]
        for name in ("arcsin", "arccos", "arctanh", "arcsinh", "arccosh", "log"):
            actual = getattr(np, name)(z).tolist()
            expected = getattr(ref, name)(z)
            ref.testing.assert_allclose(actual, expected, rtol=3e-15, atol=1e-16)
        self.assertAlmostEqual(
            float(np.log(z[0]).real) / float(ref.log(z[0]).real), 1, places=14
        )

    def test_generalized_axes_and_object_loops(self):
        def observe(xp):
            x = xp.array([[1 + 2j, 3], [4j, -1], [5, 6 - 3j]])
            y = xp.arange(6).reshape(2, 3)
            z = xp.array([0, "a", None, 2], dtype=object)
            return (
                xp.vecdot(x, y, axes=[0, -1, 1], keepdims=True).tolist(),
                xp.matmul(x, y, axes=[(0, 1), (0, 1), (1, 0)]).tolist(),
                xp.logical_or(z, 9).tolist(),
                xp.logical_and(z, 9).tolist(),
                xp.add([1.2, 2.9], 0.9, sig="ii->i", casting="unsafe").tolist(),
                xp.sum(xp.arange(128, dtype="e")[::-1]).item(),
            )

        self.assertEqual(observe(np), observe(ref))

    def test_scalar_component_byte_swap(self):
        def observe(xp):
            z = xp.clongdouble(2.2 - 1.1j)
            swapped = z.byteswap()
            dt = z.dtype.newbyteorder()
            return (
                complex(xp.frombuffer(swapped.tobytes(), dt)[0]),
                float(swapped.real.byteswap()),
                float(swapped.imag.byteswap()),
            )

        self.assertEqual(observe(np), observe(ref))

    def check_values(self, x, y):
        if isinstance(y, tuple):
            self.assertIsInstance(x, tuple)
            for left, right in zip(x, y, strict=True):
                self.check_values(left, right)
            return
        if not hasattr(y, "dtype"):
            self.assertEqual(x, y)
            return
        self.assertEqual(x.dtype.name, y.dtype.name)
        self.assertEqual(x.shape, y.shape)
        if y.dtype.kind in "fc":
            tol = {"float16": 0.002, "float32": 1e-6, "complex64": 1e-6}.get(
                y.dtype.name, 1e-13
            )
            ref.testing.assert_allclose(
                x.tolist(), y.tolist(), rtol=tol, atol=tol, equal_nan=True
            )
        else:
            self.assertEqual(x.tolist(), y.tolist())

    def compare(self, operation, *args):
        try:
            expected = operation(ref, *args)
        except (TypeError, ValueError, OverflowError) as e:
            with self.assertRaises((TypeError, ValueError, OverflowError)) as seen:
                operation(np, *args)
            self.assertEqual(type(seen.exception).__name__, type(e).__name__)
        else:
            self.check_values(operation(np, *args), expected)

    def test_scalar_operators(self):
        import operator

        for code, val in product("efdgFDG", [1, 1.125, 1.25 + 1j]):
            for op in (
                operator.eq,
                operator.lt,
                operator.ge,
                operator.add,
                operator.truediv,
                operator.pow,
            ):
                with self.subTest(code=code, operation=op.__name__, rhs=val):
                    self.compare(lambda xp: op(xp.dtype(code).type(2), val))
        for code in "efdg":
            for a, b in ((-0.0, -2.0), (2.0, -2.0), (-3.0, 2.0), (1.0, 0.1)):

                def divide(xp):
                    cast = xp.dtype(code).type
                    q, r = divmod(cast(a), cast(b))
                    return q, r, xp.signbit(q), xp.signbit(r)

                self.compare(divide)
        for a, b in (("M8[D]", "i4"), ("m8[Y]", "?"), ("m8[D]", "M8[D]"), ("S1", "i1")):
            self.compare(lambda xp: xp.array([1], a) == xp.array([1], b))

    def test_numeric_boundaries(self):
        for left, right in (
            ("i4", "i4"),
            (">i4", "i2"),
            ("S8", "S3"),
            ("U10", "i1"),
            ("i4,f8", "i8,>f8"),
        ):

            def promoted(xp):
                a = xp.dtype(left, metadata={"source": "a"})
                b = xp.dtype(right, metadata={"source": "b"})
                t = xp.promote_types(a, b)
                return t.descr, t.metadata, t is a, t is b

            self.assertEqual(promoted(np), promoted(ref))
        for code in ("i1", "u4", "f4", "f8"):
            self.compare(
                lambda xp: xp.clip(xp.arange(4, dtype=code), min=-(2**50), max=2)
            )
            self.compare(
                lambda xp: xp.zeros((2, 2), dtype=type(xp.dtype(code)), order="F")
            )

        def broadcast_trace(xp):
            pair = xp.broadcast(xp.arange(2).reshape(2, 1), xp.arange(3))
            x, y = pair.iters
            return [(x.coords, y.coords) for _ in pair]

        self.assertEqual(broadcast_trace(np), broadcast_trace(ref))

    def test_numeric_promotion_and_casts(self):
        for a, b in product(CODES, repeat=2):
            with self.subTest(left=a, right=b):
                self.assertEqual(
                    np.promote_types(a, b).name, ref.promote_types(a, b).name
                )
                for mode in ("no", "equiv", "safe", "same_kind", "unsafe"):
                    self.assertEqual(
                        np.can_cast(a, b, mode), ref.can_cast(a, b, mode), mode
                    )

    def test_nested_descriptors(self):
        def shapes(xp):
            dt = xp.dtype(
                [(("owner", "name"), "U5"), ("p", ">i2", 2), ("v", "f8")], align=True
            )

            class Hint:
                __numpy_dtype__ = dt
                dtype = xp.dtype("f4")

            selected = dt[["v", "name"]]
            canonical = xp.result_type(selected)
            return (
                repr(dt),
                dt.descr,
                dt.str,
                dt.itemsize,
                dt.alignment,
                dt["owner"].str,
                str(xp.dtype(Hint())),
                repr(selected),
                canonical.descr,
                canonical.itemsize,
            )

        self.assertEqual(shapes(np), shapes(ref))

    def test_scaled_double_loops(self):
        def results(xp):
            scaled = xp._core._multiarray_umath._get_sfloat_dtype()
            a = xp.array([0.1, 0.2, 3.7, 1.0e6], dtype=scaled(3.1))
            b = xp.array([0.2, 0.3, 7.2, -1.0e5], dtype=scaled(-4.2))
            return [
                (r.dtype.get_scaling(), r.view(float).tobytes())
                for r in (a, a.astype(b.dtype), b, a * b, a + b, a[::-1].copy())
            ]

        self.assertEqual(results(np), results(ref))
        x = [3.0e-323, 1.0e-300, 1.1935483870967742, 1.0e100, 3.0e200]
        y = [4.0e-323, 1.0e-299, 2.3225806451612905, 1.0e99, 4.0e200]
        ref.testing.assert_array_max_ulp(np.hypot(x, y).tolist(), ref.hypot(x, y), 1)

    def test_descriptor_classes(self):
        self.assertEqual(set(np.dtypes.__all__), set(ref.dtypes.__all__))
        for code in CODES + "qQOSUVTMm":
            with self.subTest(code=code):
                self.assertEqual(
                    type(np.dtype(code)).__name__, type(ref.dtype(code)).__name__
                )

    def test_array_struct_and_exact_casts(self):
        class Export:
            def __init__(self, a):
                self.__array_struct__ = a.__array_struct__

        a = np.arange(12, dtype="i4").reshape(3, 4)
        interface = Export(a[::-1, ::2])
        external = ref.asarray(interface)
        self.assertEqual(external.strides, (-16, 8))
        self.assertEqual(external.tolist(), [[8, 10], [4, 6], [0, 2]])
        external[1, 1] = 77
        self.assertEqual(int(a[1, 2]), 77)
        self.assertEqual(np.asarray(interface).tolist(), external.tolist())
        for kind in ("M", "m"):

            def convert(lib):
                values = [2**63 - 1, 2**62 + 1, -(2**62) - 1, 2**62, -(2**62)]
                return (
                    lib.array(values, dtype=kind + "8[4D]")
                    .astype(kind + "8[M]")
                    .view("i8")
                    .tolist()
                )

            self.assertEqual(convert(np), convert(ref))
        for lib in (np, ref):
            with self.assertRaises(ValueError):
                lib.array([3.25]).astype("i2", casting="same_value")

    def test_strided_products_and_index_reductions(self):
        def sample(xp):
            a = xp.arange(48, dtype="f8").reshape(2, 4, 6)[:, ::-1, ::2]
            b = xp.arange(9, dtype="i4").reshape(3, 3).T
            mat = a.copy()
            mat @= b
            dates = xp.array(["2025-10", "NaT", "2030-07"], dtype="M8[M]")
            return (
                mat.tolist(),
                xp.dot(a[1], b[:, 1].astype("f8")).tolist(),
                a.ravel("K").tolist(),
                a.ravel("K").flags.owndata,
                dates.argmax().item(),
                dates.argmin().item(),
                xp.round(a[0].T).strides,
            )

        self.assertEqual(sample(np), sample(ref))

    def test_array_discovery_and_protocols(self):
        import pickle

        def sample(xp):
            x = xp.arange(stop=24, device="cpu").reshape(2, 3, 4)
            y = x.transpose(2, 0, 1)
            buffers = []
            data = pickle.dumps(y, 5, buffer_callback=buffers.append)
            z = pickle.loads(data, buffers=buffers)
            records = xp.array([1, 2], dtype="i,i")
            scalar = records[0]
            v = xp.array([b"ab", b"cd"], dtype=object).astype("V")
            return (
                len(buffers),
                z.strides,
                z.tolist(),
                v.dtype.str,
                v.tobytes(),
                xp.asarray(scalar).base is scalar,
                xp.asarray(scalar, dtype=scalar.dtype).base is None,
                xp.zeros_like(xp.empty(2, dtype="O,(3,)O"))["f1"].tolist(),
                xp.fromstring("0 -2.3 0.0", dtype=bool, sep=" ").tolist(),
                xp.array([[1, 2], [3, 4]], dtype=object, ndmax=1).tolist(),
            )

        self.assertEqual(sample(np), sample(ref))

    def test_layout_and_bytes(self):
        for code in CODES + "qQ":
            for prefix in ("<", ">"):
                with self.subTest(code=code, prefix=prefix):
                    dt = prefix + code
                    x, y = np.dtype(dt), ref.dtype(dt)
                    for prop in (
                        "name",
                        "str",
                        "alignment",
                        "itemsize",
                        "kind",
                        "char",
                        "byteorder",
                        "num",
                    ):
                        self.assertEqual(getattr(x, prop), getattr(y, prop), prop)
                    self.assertEqual(
                        np.array([1, 2, 3], dt).tobytes(),
                        ref.array([1, 2, 3], dt).tobytes(),
                    )
        for dt, values in [
            ("e", [-0.0, 2**-24, -(2**-14), 1 + 2**-11, 65504.0, ref.inf]),
            (">c8", [0.1 - 0.2j, -3.5j]),
            ("<U4", ["abc", "π", "编译"]),
            (">S4", [b"hello", b"hi"]),
            ([("a", "i2"), ("b", ">f4")], [(1, 0.25), (-2, 1.75)]),
            ("M8[D]", ["1970-01-01", "1999-12-31", "2024-02-29", "NaT"]),
        ]:
            with self.subTest(dtype=dt):
                self.assertEqual(
                    np.array(values, dt).tobytes(), ref.array(values, dt).tobytes()
                )

    def test_ufunc_names_and_loops(self):
        names = set()
        for key in ref.__all__:
            original = getattr(ref, key)
            if not isinstance(original, ref.ufunc):
                continue
            new = getattr(np, key)
            self.assertIsInstance(new, np.ufunc)
            self.assertIs(new, getattr(np, original.__name__))
            self.assertEqual(
                (new.nin, new.nout, new.identity, new.signature),
                (original.nin, original.nout, original.identity, original.signature),
            )
            names.add(original.__name__)
        self.assertEqual(len(names), 90)
        with np.errstate(all="ignore"), ref.errstate(all="ignore"):
            for name, code in product(sorted(names), CODES):
                with self.subTest(name=name, code=code):
                    self.compare(elementwise, name, code)

    def test_binary_type_pairs(self):
        # A common valid shape for elementwise and generalized binary ufuncs.
        funcs = {
            getattr(ref, n).__name__
            for n in ref.__all__
            if isinstance(getattr(ref, n), ref.ufunc) and getattr(ref, n).nin == 2
        }
        self.assertEqual(len(funcs), 42)
        samples = {(xp, c): xp.array([[1]], dtype=c) for xp in (ref, np) for c in CODES}

        def binary(xp, name, a, b):
            return getattr(xp, name)(samples[xp, a], samples[xp, b])

        with np.errstate(all="ignore"), ref.errstate(all="ignore"):
            for name, a, b in product(sorted(funcs), CODES, CODES):
                with self.subTest(name=name, a=a, b=b):
                    self.compare(binary, name, a, b)

    def test_reductions(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for name, axis, code in product(REDUCTIONS, (0, 1, None), CODES):
                with self.subTest(name=name, code=code, axis=axis):
                    self.compare(reduction, name, code, axis)

    def test_views_and_masks(self):
        def case(xp):
            a = xp.arange(24, dtype="i2").reshape(2, 3, 4)[:, :, ::-1]
            out = xp.zeros((2, 3, 4), dtype="f4")[:, ::-1, :]
            xp.add(a, 0.5, where=a > 4, out=out)
            return (
                out,
                xp.add.reduce(
                    a, axis=(0, -1), where=a % 2 == 0, initial=5, keepdims=True
                ),
                xp.mean(a, axis=-1, where=[True, False, True, False]),
                xp.maximum.reduce(a, axis=(), initial=7),
                xp.add.reduceat(a, [0, 3, 1, 1], axis=-1),
                xp.multiply.accumulate(a, axis=1),
                xp.std(a, axis=(1, 2), ddof=1, keepdims=True),
            )

        self.compare(case)

    def test_double_vectors_and_scalar_broadcast(self):
        def observe(xp):
            x = xp.array([8.0, -0.0, 2.0**-1022, 1.0, -2.0, 1e308])[1:]
            y = xp.array([0.0, 0.5, -3.0, 0.125, 4.0])
            with xp.errstate(all="ignore"):
                output = [
                    f(a, b).tobytes()
                    for f in (xp.add, xp.subtract, xp.multiply)
                    for a, b in ((x, y), (2, x), (x, -0.5))
                ]
            for a, b in [
                (1e308, 8.0),
                (np.inf, 0.0),
                (2.0**-1022, 1.0 / 3),
                (2.0**-1022, 0.5),
            ]:
                with xp.errstate(all="raise"):
                    try:
                        output.append((xp.array([a]) * b).tobytes())
                    except FloatingPointError as error:
                        output.append(str(error))
            return output

        self.assertEqual(observe(np), observe(ref))

    def test_float_edges(self):
        for f in (
            "sqrt",
            "log",
            "log1p",
            "exp",
            "cos",
            "sin",
            "arctan",
            "cbrt",
            "tanh",
        ):
            with (
                self.subTest(name=f),
                np.errstate(all="ignore"),
                ref.errstate(all="ignore"),
            ):
                values = [
                    -ref.inf,
                    -12.0,
                    -1.0,
                    -0.0,
                    0.0,
                    1e-9,
                    0.75,
                    1.0,
                    20.0,
                    1e30,
                    ref.inf,
                    ref.nan,
                ]
                self.check_values(getattr(np, f)(values), getattr(ref, f)(values))
        for code in "efd":

            def neighbors(xp):
                a = xp.array([-1, -0.0, 0.0, 1.0], code)
                return xp.nextafter(a, xp.array([0.0, -1.0, 1.0, 0.0], code)).tobytes()

            self.assertEqual(neighbors(np), neighbors(ref))

    def test_product_type_pairs(self):
        for left, right in product(CODES, repeat=2):
            a = ref.array([1, 0, 3, 2], dtype=left)
            b = ref.array([1, 2, 3, 1], dtype=right)
            if left in "FD":
                a[0] = 1 - 2j
            if right in "FD":
                b[2] = 2 + 1j
            x = np.array(a.tolist(), left)
            y = np.array(b.tolist(), right)
            for op in ("dot", "inner", "vdot", "einsum"):
                with self.subTest(op=op, left=left, right=right):
                    args = ("i,i->",) if op == "einsum" else ()
                    actual = getattr(np, op)(*args, x[::-1], y)
                    expected = getattr(ref, op)(*args, a[::-1], b)
                    self.check_values(actual, expected)
                    self.assertEqual(
                        isinstance(actual, np.ndarray),
                        isinstance(expected, ref.ndarray),
                    )

    def test_buffered_einsum(self):
        def reduce(m):
            x = m.broadcast_to(m.array(1.0 + 8196 * 2**-52), 100000)
            return float(m.einsum("i->", x))

        self.assertEqual(reduce(np), reduce(ref))

    def test_einsum_expressions(self):
        cases = [
            ("ii", (3, 3)),
            ("iji->ji", (2, 3, 2)),
            ("...ij,...jk->...ik", (2, 1, 3, 4), (3, 4, 2)),
            ("ij,jk,kl->il", (2, 3), (3, 1), (1, 4)),
            ("ij,jk,kl->li", (2, 3), (3, 4), (4, 5)),
            ("ij,ji->", (2, 3), (3, 2)),
            ("ij,ij->ji", (2, 3), (2, 3)),
            ("ij,kl->ljki", (2, 3), (4, 5)),
            ("ab,bc,cd,de", (2, 3), (3, 2), (2, 4), (4, 2)),
            ("...i,i->...", (2, 1, 3), (3,)),
            ("...,...->...", (2, 1), (3,)),
            ("ab,bc->ac", (4, 0), (0, 3)),
            ("ab,bc->ac", (0, 4), (4, 3)),
            ("a,b,c->abc", (2,), (3,), (2,)),
            ("i,i", (1,), (3,)),
            (",ij->ij", (), (2, 3)),
            ("ii,j->ij", (3, 3), (4,)),
            ("iij,jkk->ik", (2, 2, 3), (3, 4, 4)),
            ("ij->j", (0, 3)),
        ]
        for expr, *shapes in cases:

            def evaluate(xp, method, expr=expr, shapes=shapes):
                args = []
                for shape in shapes:
                    a = xp.arange(int(ref.prod(shape)), dtype="f8").reshape(shape)
                    args.append(a[..., ::-1] if a.ndim else a)
                return xp.einsum(expr, *args, optimize=method)

            for method in (False, "greedy", "optimal"):
                with self.subTest(expr=expr, shapes=shapes, method=method):
                    left, right = evaluate(np, method), evaluate(ref, method)
                    self.check_values(left, right)
                    self.assertEqual(
                        isinstance(left, np.ndarray), isinstance(right, ref.ndarray)
                    )

    def test_strided_transforms_and_masks(self):
        def evaluate(xp):
            a = xp.arange(30.0, dtype="d").reshape(2, 15).T[12:1:-2]
            b = xp.array([[2, 3], [-4, 5], [7, 8]])[::-1].T
            c = a @ b
            d = xp.array(c.T, order="C").T
            same = xp.isclose(c, d)
            d[1, 0] = xp.nan
            diff = ~xp.isclose(c, d)
            return (
                c.tolist(),
                same.tolist(),
                same.strides,
                diff.tolist(),
                int(diff.sum()),
            )

        self.assertEqual(evaluate(np), evaluate(ref))

    def test_product_shapes_and_strides(self):
        def results(xp):
            a = xp.arange(24, dtype="i2").reshape(2, 3, 4)[:, ::-1, :]
            b = xp.arange(40, dtype="f4").reshape(2, 4, 5)[:, ::-1, :]
            return [
                a.dot(b),
                xp.inner(a, a),
                xp.vdot(a, a.T),
                xp.tensordot(a, b, axes=([0, -1], [0, 1])),
                xp.tensordot(a, b, axes=0),
                xp.tensordot(a, a, axes=3),
                xp.linalg.tensordot(a, b, axes=(2, 1)),
                xp.linalg.matmul(a, b),
                xp.linalg.vecdot(a, a, axis=1),
                xp.linalg.diagonal(a, offset=-1),
                xp.linalg.trace(a, offset=1),
                xp.diagonal(a, axis1=2, axis2=0),
                a.trace(0, 0, 2),
                xp.linalg.matrix_transpose(a),
                xp.kron(a, b[0]),
                xp.einsum(a, [Ellipsis, 0, 1], b, [Ellipsis, 1, 2], [Ellipsis, 2, 0]),
                xp.einsum("ijk,ijk->kji", a, a, order="F"),
                xp.einsum("ijk,ijk->kji", a, a, order="C"),
                xp.einsum("ijk,ijk->kji", a, a, order="K"),
                xp.einsum("ij,jk->ik", a[0], b[0], optimize=True),
            ]

        for i, (x, y) in enumerate(zip(results(np), results(ref), strict=True)):
            with self.subTest(i=i):
                self.check_values(x, y)
                if isinstance(y, ref.ndarray):
                    self.assertEqual(x.strides, y.strides)

    def test_contraction_errors(self):
        for operation in (
            lambda xp: xp.einsum("ii", xp.ones((1, 3))),
            lambda xp: xp.einsum("ij,j->i", xp.ones((2, 3)), xp.ones(4)),
            lambda xp: xp.einsum("...i->i", xp.ones((2, 3))),
            lambda xp: xp.einsum("i->", [1], dtype="i1"),
            lambda xp: xp.einsum("i->ii", [1]),
            lambda xp: xp.einsum([1], [52]),
            lambda xp: xp.einsum("...,...", [1, 2]),
            lambda xp: xp.dot([2], [2, 3]),
            lambda xp: xp.dot(xp.eye(2), xp.eye(2), out=xp.eye(2).T),
            lambda xp: xp.tensordot(xp.eye(2), xp.eye(2), axes=([0], [0, 1])),
            lambda xp: xp.diagonal(xp.eye(2), 0.25),
            lambda xp: xp.linalg.multi_dot([xp.eye(3), xp.ones(3), xp.eye(3)]),
        ):
            with self.subTest(line=operation.__code__.co_firstlineno):
                self.compare(operation)

    def test_products_output_and_mixed_precision(self):
        def operations(xp):
            a = xp.arange(12, dtype="i8").reshape(3, 4)
            x = a[:, ::-1]
            buf = xp.zeros((3, 6), dtype="f8")
            out = buf[:, 1::2]
            self.assertIs(xp.einsum("ij,kj->ik", x, a, out=out), out)
            wide = xp.zeros((), dtype="f8")
            small = xp.array([100, 100], dtype="i1")
            self.assertIs(xp.einsum("i,i", small, small, out=wide), wide)
            self.assertIs(xp.einsum("ij,ij->ij", a, x, out=a), a)
            chain = [a, x.T, a, a.T]
            return [
                buf,
                wide,
                a,
                xp.einsum("ij,jk->ik", a, a.T, optimize=True, dtype="f4"),
                xp.einsum("ij,jk->ik", a, a.T, dtype="f4", casting="unsafe"),
                xp.linalg.multi_dot(chain),
                xp.linalg.multi_dot([a[1], x.T, a, a[0]]),
                xp.linalg.outer(a[1], x[1]),
                xp.outer(a, x.T, out=xp.zeros((12, 12), dtype="f8")),
            ]

        for x, y in zip(operations(np), operations(ref), strict=True):
            self.check_values(x, y)
