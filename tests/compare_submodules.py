"""Differential checks for the NumPy 2.4.4 submodule inventory."""

import io
import unittest
import warnings

import numpy as ref
import pcc_numpy as np
from tools.numpy_inventory import public_rows


class ModuleComparison(unittest.TestCase):
    def test_public_function_identity(self):
        def metadata(xp):
            values = (
                xp.ndarray,
                xp.amax,
                xp.amin,
                xp.min,
                xp.max,
                xp.fft.fft,
                xp.linalg.solve,
                xp.strings.capitalize,
                xp.recarray,
            )
            return [
                (x.__name__, x.__module__.removeprefix(xp.__name__)) for x in values
            ]

        self.assertEqual(metadata(np), metadata(ref))

    def test_ctypes_interchange(self):
        import ctypes

        def observe(xp):
            class Entry(ctypes.Structure):
                _fields_ = [("key", ctypes.c_int16), ("data", ctypes.c_int32)]

            data = (Entry * 3)(Entry(1, 10), Entry(2, 20), Entry(3, 30))
            view = xp.ctypeslib.as_array(ctypes.pointer(data[0]), shape=(3,))
            view["data"][1] = 23
            aligned = xp.dtype([("a", "i2"), ("b", "i4")], align=True)
            ct = xp.ctypeslib.as_ctypes_type(aligned)
            return (
                data[1].data,
                view.dtype.descr,
                view.strides,
                view.tolist(),
                ctypes.sizeof(ct),
                ct.b.offset,
                xp.zeros((2, 3), order="F").flags.num,
            )

        self.assertEqual(observe(np), observe(ref))

    def test_strided_buffers_and_overlap(self):
        def observe(xp):
            a = xp.arange(80, dtype="i2")
            left, right = a[::-3], a[1::6]
            observations = [
                xp.shares_memory(left, right),
                xp.shares_memory(left, a[2::6]),
                xp.shares_memory(left, a.view("u1")[3::12]),
            ]
            for dtype in ("i1", "u2", "i4", "f4", "f8", "c8", "c16"):
                values = xp.arange(100).astype(dtype)
                xp.add(values[::2], values[-1:], out=values[::-2])
                xp.add(values[::-2], values[::2], out=values[::2])
                observations.append(values.tolist())
            if hasattr(bytes, "__buffer__"):
                for scalar in (
                    xp.int16(-1),
                    xp.float16(0.5),
                    xp.complex64(1 + 2j),
                    xp.str_("汉字"),
                ):
                    v = memoryview(scalar)
                    observations.append(
                        (v.format, v.shape, v.strides, v.readonly, v.tobytes())
                    )
                b = memoryview(a[::-3])
                observations.append((b.format, b.shape, b.strides, b.tobytes()))
            return observations

        self.assertEqual(observe(np), observe(ref))

    def test_vector_lanes_against_arrays(self):
        from pcc_numpy._core._simd import targets

        for impl in targets.values():
            for kind, code in (
                ("u8", "u1"),
                ("s16", "i2"),
                ("u32", "u4"),
                ("f32", "f4"),
                ("f64", "f8"),
            ):
                n = getattr(impl, "nlanes_" + kind)
                load = getattr(impl, "load_" + kind)
                a = ref.arange(n, dtype=code)
                b = a[::-1]
                for name, op in (
                    ("add", ref.add),
                    ("sub", ref.subtract),
                    ("mul", ref.multiply),
                ):
                    got = getattr(impl, name + "_" + kind)(
                        load(a.tolist()), load(b.tolist())
                    )
                    self.assertEqual(list(got), op(a, b).tolist())
                if kind.startswith("f"):
                    v = load([i + 0.5 for i in range(n)])
                    self.assertEqual(
                        list(getattr(impl, "rint_" + kind)(v)),
                        ref.rint(a + 0.5).tolist(),
                    )

    def test_array_reference_pickle_protocols(self):
        import pickle
        from pcc_numpy import _pickle

        for protocol in (2, 3, 4, 5):
            for original in (
                ref.arange(12).reshape(3, 4).T,
                ref.array(3.5),
                ref.uint64(10),
                ref.arange(5)[::-1],
            ):
                restored = _pickle.loads(pickle.dumps(original, protocol))
                self.assertEqual(restored.dtype.str, original.dtype.str)
                self.assertEqual(restored.shape, original.shape)
                self.assertEqual(restored.tobytes(), original.tobytes())

    def test_boundary_values_and_subclass(self):
        def observe(xp):
            class Tagged(xp.ndarray):
                def __array_finalize__(self, src):
                    self.tag = getattr(src, "tag", None)

            a = xp.arange(9).reshape(3, 3).view(Tagged)
            a.tag = "source"
            items = [
                a.diagonal(),
                a.argsort(),
                a.repeat(2),
                a.take([1]),
                a.round(),
                a.imag,
                a.compress([True]),
            ]
            signs = xp.sign(
                xp.array([complex(xp.inf, 1), complex(2, -xp.inf), -3 + 4j])
            )
            return (
                [x.tag for x in items],
                signs.tolist(),
                xp.arange(0, 1e-100, 1e308).tolist(),
            )

        self.assertEqual(observe(np), observe(ref))

    def test_deprecated_access_warnings(self):
        def observed(lib):
            result = []
            for f in (
                lambda: lib.dtype("a4"),
                lambda: lib.dtype("f,(2)f"),
                lambda: lib.arange(3).flat[True],
                lambda: lib.finfo(None),
                lambda: lib.bincount([0.5, 1.2]),
                lambda: hasattr(lib, "str"),
            ):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    f()
                    result.append([w.category.__name__ for w in caught])
            return result

        self.assertEqual(observed(np), observed(ref))

    def test_runtime_descriptors(self):
        def observe(xp):
            from importlib import import_module

            internal = import_module(xp.__name__ + "._core._internal")
            arr = xp.arange(5)
            ma = xp._core.multiarray
            return (
                tuple(
                    (ma.get_handler_name(a), ma.get_handler_version(a))
                    for a in (arr, arr[::2])
                ),
                [
                    internal._dtype_from_pep3118(s).descr
                    for s in ("T{h:x:h:y:}", "T{>i:a:(2)f:b:}", "T{b:x:xxxb:y:}")
                ],
                sorted(xp.show_config("dicts").keys()),
            )

        self.assertEqual(observe(np), observe(ref))

    def test_record_buffer_views(self):
        def observe(xp):
            dt = xp.dtype([("name", "U16"), ("grades", "f8", (2,))])
            a = xp.array([("one", (1.0, 2.0)), ("two", (3.0, 4.0))], dtype=dt)
            record = a[1]
            view = record.__buffer__(0)
            original = view.tobytes()
            a["grades"][1, 1] = 8.0
            return (
                view.shape,
                view.strides,
                view.itemsize,
                view.readonly,
                original,
                view.tobytes(),
            )

        if hasattr(ref.void, "__buffer__"):
            self.assertEqual(observe(np), observe(ref))
        else:
            self.assertEqual(
                observe(np)[-1],
                ref.array(
                    [("two", (3.0, 8.0))],
                    dtype=[("name", "U16"), ("grades", "f8", (2,))],
                ).tobytes(),
            )

    def test_iterator_layout_seek_and_casts(self):
        def observe(xp):
            a = xp.arange(12, dtype="i4").reshape(3, 4)[:, ::-1]
            with xp.nditer([a, None], op_axes=[None, [1, 0]]) as it:
                dst = it.operands[1]
                for x, y in it:
                    y[...] = x
            with xp.nditer(
                a, ["buffered", "multi_index"], op_dtypes="f8", buffersize=2, order="C"
            ) as it:
                it.iterindex = 1
                positions = [(it.iterindex, it.multi_index, float(x)) for x in it]
            raw = [
                xp.array(v, dtype="V4").tobytes()
                for v in (xp.float32(2.25), xp.int8(7), xp.complex64(2 + 3j))
            ]
            rec = xp.array([([1, 2],), ([3, 4],)], dtype=[("a", "f8", (2,))])
            casts = [
                rec.astype([("b", "f4", shape)])["b"].tolist()
                for shape in ((1,), (3,), (2, 2))
            ]
            return dst.strides, dst.tolist(), positions, raw, casts

        self.assertEqual(observe(np), observe(ref))

    def test_iterator_overlap_and_nested_buffers(self):
        def observe(xp):
            a = xp.arange(8, dtype="f4")
            with xp.nditer(
                [a[:-1], a[1:]], ["copy_if_overlap"], [["readonly"], ["readwrite"]]
            ) as it:
                for x, y in it:
                    y[...] = x
            outer, inner = xp.nested_iters(
                a.reshape(2, 4),
                [[0], [1]],
                flags=["buffered"],
                op_flags=["readwrite"],
                op_dtypes="f8",
                casting="same_kind",
                buffersize=3,
            )
            with outer, inner:
                for _ in outer:
                    for x in inner:
                        x[...] += 0.25
            return a.tolist()

        self.assertEqual(observe(np), observe(ref))

    def test_assertion_diagnostics_and_ulp_distance(self):
        for code in ("f2", "f4", "f8"):

            def distances(lib):
                values = lib.array([1.0, -1.0, 0.0, lib.inf], dtype=code)
                target = lib.nextafter(
                    values, lib.array([2.0, -2.0, 1.0, lib.inf], dtype=code)
                )
                return lib.testing.assert_array_max_ulp(values, target, maxulp=1)

            self.same(distances(np), distances(ref))

        from decimal import Decimal
        from fractions import Fraction
        from numbers import Number

        class Text(str):
            pass

        for value in (
            Decimal("1.5"),
            Fraction(0),
            Number(),
            Text("word"),
            memoryview(b"x"),
            bytearray(),
        ):
            self.assertEqual(np.isscalar(value), ref.isscalar(value))

        def message(lib):
            with self.assertRaises(AssertionError) as exc:
                lib.testing.assert_array_equal([1, 3], [1, 2])
            return str(exc.exception)

        self.assertEqual(message(np), message(ref))

    def test_formatting_and_scalar_representations(self):
        def samples(lib):
            for code in "bhiqlBHIQLefdgFDG":
                yield repr(lib.dtype(code).type(1))
            for code, value in [
                ("f4", 1.2),
                ("U1", "é"),
                ("S1", b"a"),
                ("M8[Y]", "2003"),
            ]:
                yield repr(lib.array(value, dtype=code)[()])
            yield repr(lib.array([(1.23, True)], dtype="f4,?"))
            yield repr(lib.array([1.25, -0.0, 1e123]))
            yield str(lib.array([1 + 2j, 1.75 - 0.125j]))
            yield str(lib.arange(12).reshape(3, 4))

        for legacy in [False, "1.25", "1.13"]:
            for mode in ["unique", "maxprec", "maxprec_equal", "fixed"]:
                opts = dict(legacy=legacy, floatmode=mode, precision=3, linewidth=21)
                with np.printoptions(**opts), ref.printoptions(**opts):
                    if legacy == "1.13" and mode == "unique":
                        for lib in (np, ref):
                            with self.assertRaises(TypeError):
                                repr(lib.array([1.25, 1e123]))
                    else:
                        self.assertEqual(
                            list(samples(np)), list(samples(ref)), (legacy, mode)
                        )

    def same(self, a, b, tol=2.0e-10):
        if isinstance(b, tuple):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.same(x, y, tol)
            return
        a, b = np.asarray(a), ref.asarray(b)
        self.assertEqual(a.shape, b.shape)
        self.assertEqual(a.dtype.str, b.dtype.str)
        if b.dtype.kind in "fc":
            ref.testing.assert_allclose(a.tolist(), b.tolist(), rtol=tol, atol=tol)
        else:
            self.assertEqual(a.dtype.descr, b.dtype.descr)
            self.assertEqual(a.tolist(), b.tolist())

    def test_complex_special_values_and_unary_loops(self):
        def unary(m):
            return sorted(
                k
                for k, f in vars(m._core.umath).items()
                if isinstance(f, m.ufunc) and "O->O" in f.types
            )

        self.assertEqual(unary(np), unary(ref))

        def components(m):
            from itertools import product

            vals = [0.0, -0.0, 1.0, -1.0, m.inf, -m.inf, m.nan]
            a = m.array([complex(x, y) for x, y in product(vals, repeat=2)])
            with m.errstate(all="ignore"):
                for v in (m.exp(a), m.log(a), m.sqrt(a), a**2):
                    yield v.real.tolist()
                    yield v.imag.tolist()

        for actual, expected in zip(components(np), components(ref), strict=True):
            ref.testing.assert_allclose(
                actual, expected, atol=1e-15, rtol=1e-15, equal_nan=True
            )

    def test_time_units_and_calendar(self):
        def observations(m):
            dates = m.array(["1969-12-31", "1900-03-01", "2000-02-29", "NaT"], "M8")
            intervals = m.array([-20, -1, 0, 7, 123], "m8[h]")
            q, r = divmod(intervals, m.timedelta64(-43, "m"))
            series = m.arange("2000-02-28", 7, 2, dtype="M8")
            cal = m.busdaycalendar(weekmask="Mon Wed Fri", holidays=["2000-03-01"])
            rolled = m.busday_offset(series, 1, roll="modifiedfollowing", busdaycal=cal)
            return (
                dates.tolist(),
                series.tolist(),
                q.tolist(),
                r.tolist(),
                rolled.tolist(),
                m.datetime_as_string(dates, unit="ns").tolist(),
                (intervals * 1.5).tolist(),
                (intervals / 2).tolist(),
                (dates + m.timedelta64(3, "h")).tobytes(),
            )

        self.assertEqual(observations(np), observations(ref))
        import pickle

        for spec in (">M8[7D]", "m8[3h]", "M8[ns]"):
            buf = io.BytesIO(pickle.dumps(ref.dtype(spec)))
            self.assertEqual(np.load(buf, allow_pickle=True), np.dtype(spec))

    def test_public_interfaces(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PendingDeprecationWarning)
            rows = list(public_rows())
        self.assertFalse([(g, k, u, l) for g, k, u, l, _ in rows if u != l])
        self.assertGreater(len(rows), 1900)
        for name in (
            "fft",
            "linalg",
            "ma",
            "random",
            "testing",
            "rec",
            "polynomial",
            "strings",
        ):
            with self.subTest(name=name):
                self.assertEqual(
                    set(getattr(np, name).__all__), set(getattr(ref, name).__all__)
                )

    def test_fft(self):
        for n in (1, 2, 5, 8, 15, 29, 37):
            for norm in (None, "ortho", "forward"):
                with self.subTest(n=n, norm=norm):
                    x = [1.0, 2.0, -4.0, 0.25, 2.5]
                    for fn in ("fft", "ifft", "rfft", "irfft", "hfft", "ihfft"):
                        self.same(
                            getattr(np.fft, fn)(x, n, norm=norm),
                            getattr(ref.fft, fn)(x, n, norm=norm),
                        )
        for fn in (
            "fft2",
            "ifft2",
            "fftn",
            "ifftn",
            "rfftn",
            "irfftn",
            "rfft2",
            "irfft2",
            "fftshift",
            "ifftshift",
        ):

            def call(m):
                a = m.arange(24, dtype="f4").reshape(2, 3, 4)[:, :, ::-1]
                return getattr(m.fft, fn)(a, axes=(2, 1))

            with self.subTest(fn=fn):
                self.same(call(np), call(ref), 1e-5)

    def test_factorizations(self):
        for dt in ("f4", "f8", "c16"):
            for shape in ((3, 4), (4, 3), (3, 3), (2, 3, 4)):
                with self.subTest(dtype=dt, shape=shape):
                    a = np.arange(int(ref.prod(shape)), dtype=dt).reshape(shape)
                    a = (a % 7 if dt != "c16" else a + 1j * (a.real % 5)).astype(dt)
                    b = ref.array(a.tolist(), dtype=dt)
                    tol = 2.0e-5 if dt == "f4" else 2.0e-10
                    for full in (True, False):
                        u, s, vh = np.linalg.svd(a, full_matrices=full)
                        k = s.shape[-1]
                        self.same(s, ref.linalg.svdvals(b), tol)
                        self.same(
                            (u[..., :k] * s[..., None, :]) @ vh[..., :k, :], b, tol
                        )
                        self.same(
                            u.conj().mT @ u,
                            ref.broadcast_to(
                                ref.eye(u.shape[-1], dtype=dt),
                                shape[:-2] + (u.shape[-1],) * 2,
                            ),
                            tol,
                        )
                    q, r = np.linalg.qr(a)
                    self.same(q @ r, b, tol)
                    self.same(np.linalg.matrix_rank(a), ref.linalg.matrix_rank(b))
                    self.same(
                        np.linalg.pinv(a, rtol=1.0e-5),
                        ref.linalg.pinv(b, rtol=1.0e-5),
                        tol,
                    )

    def test_projected_least_squares(self):
        a = [[3.0, 1.0], [1.0, 4.0], [-2.0, 5.0], [3.0, 0.0]]
        b = [[4.0, -1.0], [3.0, 4.0], [-2.0, 1.0], [2.0, 3.0]]
        for dtype in ("d", "D"):
            left = np.array(a, dtype=dtype)
            if dtype == "D":
                left[:, 1] += 1.0j
            for rcond in (None, -1.0, 0.8):
                got = np.linalg.lstsq(left, b, rcond=rcond)
                expected = ref.linalg.lstsq(ref.array(left.tolist()), b, rcond=rcond)
                for x, y in zip(got, expected, strict=True):
                    self.same(x, y)

    def test_linear_algebra_subclass_results(self):
        def results(xp):
            class MatrixSubclass(xp.ndarray):
                pass

            a = xp.array([[3.0, 1.0], [1.0, 2.0]]).view(MatrixSubclass)
            b = xp.array([[4.0], [3.0]]).view(MatrixSubclass)
            la = xp.linalg
            outputs = (
                la.solve(a, xp.asarray(b)),
                la.solve(xp.asarray(a), b),
                la.inv(a),
                la.pinv(a),
                la.cholesky(a),
                *la.eig(a),
                *la.eigh(a),
                *la.qr(a),
                *la.qr(a, mode="raw"),
                *la.svd(a),
                *la.lstsq(a, b)[:2],
            )
            return [(type(v).__name__, v.shape, v.dtype.str) for v in outputs]

        self.assertEqual(results(np), results(ref))

    def test_solve_and_norm(self):
        def cases(m):
            a = m.array([[[3.0, 1.0], [1.0, 4.0]], [[5.0, 2.0], [2.0, 7.0]]])
            l = m.linalg
            return {
                "det": lambda: l.det(a),
                "slogdet": lambda: l.slogdet(a),
                "solve": lambda: l.solve(a, [1, 3]),
                "inv": lambda: l.inv(a),
                "power": lambda: l.matrix_power(a, -2),
                "cholesky": lambda: l.cholesky(a, upper=True),
                "eigvalsh": lambda: l.eigvalsh(a),
                "cond": lambda: l.cond(a),
                "cond_inf": lambda: l.cond(a, m.inf),
                "norm": lambda: l.norm(a, axis=(0, 2), ord=1, keepdims=True),
                "vector": lambda: l.vector_norm(a, axis=(2, 0), keepdims=True),
                "matrix": lambda: l.matrix_norm(a, ord="nuc"),
                "cross": lambda: l.cross(m.arange(3), m.arange(3, 6)),
                "lstsq": lambda: l.lstsq(
                    [[1.0, 2.0], [3.0, 7.0], [4.0, 6.0]], [1.0, 2.0, 4.0]
                ),
                "tensorinv": lambda: l.tensorinv(m.eye(4).reshape(2, 2, 2, 2)),
                "tensorsolve": lambda: l.tensorsolve(
                    m.eye(4).reshape(2, 2, 2, 2), a[0]
                ),
            }

        left, right = cases(np), cases(ref)
        for name, call in left.items():
            with self.subTest(operation=name):
                self.same(call(), right[name]())

    def test_eigen_residuals(self):
        for values in (
            [[1.0, 2.0], [3.0, 4.0]],
            [[0.0, -1.0], [1.0, 0.0]],
            [[1 + 2j, 3], [0.0, -1j]],
            [[1.0, 2j], [-2j, 3.0]],
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [0.0, 7.0, 8.0]],
        ):
            with self.subTest(values=values):
                a = np.asarray(values)
                w, v = np.linalg.eig(a)

                def check_residual(v, w):
                    # Keep the product on the right independent of the
                    # implementation under test.
                    expected = ref.asarray(v.tolist(), dtype=v.dtype.str) * ref.asarray(
                        w.tolist(), dtype=w.dtype.str
                    )
                    self.same(a @ v, expected)

                check_residual(v, w)
                # The order of conjugate pairs is not prescribed.
                remaining = list(ref.linalg.eigvals(values))
                for root in w.tolist():
                    nearest = min(remaining, key=lambda value: abs(value - root))
                    self.assertAlmostEqual(abs(nearest - root), 0, places=10)
                    remaining.remove(nearest)
                if np.array_equal(a, a.conj().T):
                    w, v = np.linalg.eigh(a)
                    check_residual(v, w)
                    self.same(w, ref.linalg.eigvalsh(values))

    def test_polynomial_families(self):
        for module, prefix, cls in (
            ("polynomial", "poly", "Polynomial"),
            ("legendre", "leg", "Legendre"),
            ("chebyshev", "cheb", "Chebyshev"),
            ("laguerre", "lag", "Laguerre"),
            ("hermite", "herm", "Hermite"),
            ("hermite_e", "herme", "HermiteE"),
        ):

            def cases(m):
                sub = getattr(m.polynomial, module)
                series = getattr(sub, cls)
                x = m.array([0.1, 0.2, 0.4])
                c = [2.0, 1.0, 3.0]
                args = {
                    "add": (c, c),
                    "sub": (c, c),
                    "mul": (c, c),
                    "mulx": (c,),
                    "pow": (c, 3),
                    "div": (c, [1, 2]),
                    "fromroots": ([1.0, 2.0, 4.0],),
                    "companion": (c,),
                    "line": (1, 2),
                    "val": (x, c),
                    "vander": (x, 3),
                    "der": (c,),
                    "int": (c,),
                    "trim": (c + [0],),
                    "fit": (x, [3.0, 4.0, 7.0], 1),
                    "roots": ([-2.0, 1.0, 1.0],),
                    "val2d": (x, x, m.arange(6).reshape(2, 3)),
                    "grid2d": (x, x, m.arange(6).reshape(2, 3)),
                    "val3d": (x, x, x, m.arange(8).reshape(2, 2, 2)),
                    "grid3d": (x, x, x, m.arange(8).reshape(2, 2, 2)),
                    "vander2d": (x, x, [2, 3]),
                    "vander3d": (x, x, x, [1, 2, 1]),
                }
                if prefix != "poly":
                    args.update(gauss=(5,), weight=(x,), **{"2poly": (c,)})
                else:
                    args.update(valfromroots=(x, [2.0, -1.0]))
                if prefix == "cheb":
                    args.update(
                        pts1=(6,), pts2=(6,), interpolate=(lambda x: x**3 + 2, 4)
                    )
                calls = {
                    key: lambda k=key: getattr(sub, prefix + k)(*args[k])
                    for key in args
                }
                calls.update(
                    value=lambda: series(c)(x),
                    deriv=lambda: series(c).deriv().coef,
                    convert=lambda: (
                        series(c).convert(kind=m.polynomial.Polynomial).coef
                    ),
                    fit_class=lambda: series.fit(x, [1.0, 3.0, 5.0], 2)(x),
                    roots_class=lambda: series.fromroots([1.0, 2.0]).coef,
                )
                if prefix != "poly":
                    calls["from_poly"] = lambda: getattr(sub, "poly2" + prefix)(c)
                return calls

            left, right = cases(np), cases(ref)
            for name, call in left.items():
                with self.subTest(family=prefix, op=name):
                    self.same(call(), right[name](), 2.0e-8)

    def test_integer_words_and_distribution_streams(self):
        def make(m, kind):
            if kind == "legacy":
                return m.random.RandomState(147)
            if kind == "mt":
                return m.random.Generator(m.random.MT19937(147))
            return m.random.default_rng(147)

        for kind in ("mt", "default", "legacy"):
            for method, params in (
                ("binomial", (0, 0.25)),
                ("binomial", (8, 0.25)),
                ("binomial", (321, 0.34)),
                ("binomial", (1123, 0.73)),
                ("multinomial", (58, [0.4, 0.3, 0.3])),
                ("hypergeometric", (5, 7, 4)),
                ("hypergeometric", (152, 231, 48)),
                ("hypergeometric", (546, 1371, 1654)),
                ("hypergeometric", (12, 55, 61)),
                ("logseries", (0.8,)),
                ("beta", (0.0025, 0.0025)),
                ("beta", (0.3, 0.6)),
                ("zipf", (2.1,)),
            ):
                with self.subTest(kind=kind, method=method, params=params):
                    rng, reference = make(np, kind), make(ref, kind)
                    a = getattr(rng, method)(*params, size=128)
                    b = getattr(reference, method)(*params, size=128)
                    if method == "beta":
                        ref.testing.assert_allclose(a.tolist(), b, atol=0, rtol=2e-12)
                    else:
                        self.same(a, b)
                    self.assertEqual(rng.random(), reference.random())
        for code in ("?", "B", "b", "H", "h", "I", "i", "l", "L"):
            with self.subTest(code=code):

                def draws(m):
                    upper = 2 if code == "?" else int(m.iinfo(code).max) + 1
                    return m.random.default_rng(42).integers(
                        0, [upper, upper // 2], size=(24, 2), dtype=code
                    )

                self.same(draws(np), draws(ref))

    def test_legacy_draw_order(self):
        a, b = np.random.RandomState(range(5)), ref.random.RandomState(range(5))
        for code in ("?", "i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8"):
            high = 2 if code == "?" else 73
            self.same(a.randint(0, high, 127, code), b.randint(0, high, 127, code))
            self.assertEqual(a.get_state()[2], b.get_state()[2])
        for replace in (False, True):
            for p in (None, [0.02, 0.1, 0.16, 0.12, 0.60]):
                self.same(
                    a.choice(5, (2, 2), replace, p), b.choice(5, (2, 2), replace, p)
                )
                self.assertEqual(a.get_state()[2], b.get_state()[2])
        self.same(a.normal([1.0, 2.0], [0.0, 1.0]), b.normal([1.0, 2.0], [0.0, 1.0]))
        self.same(
            a.noncentral_chisquare(2.0, 3.0, 12), b.noncentral_chisquare(2.0, 3.0, 12)
        )
        self.same(a.random_sample(8), b.random_sample(8), 0)

    def test_generator_sampling_and_stream_position(self):
        def observe(xp):
            gen = xp.random.Generator(xp.random.MT19937(423))
            return [
                gen.choice(32, size=10, replace=False),
                gen.choice(11000, size=800, replace=False, shuffle=False),
                gen.choice(4, size=3, replace=False, p=[0.1, 0.3, 0.3, 0.3]),
                gen.multivariate_hypergeometric([2, 3, 5], 7, size=5, method="count"),
                gen.standard_gamma(3.0, size=12, dtype="f"),
                gen.dirichlet([0.001, 0, 0.04, 0.01], size=35),
                gen.binomial(50000000000, 5e-17, size=25),
                gen.random(4),
            ]

        for actual, expected in zip(observe(np), observe(ref), strict=True):
            ref.testing.assert_allclose(
                actual.tolist(),
                expected,
                rtol=2e-6 if actual.dtype.char == "f" else 2e-14,
            )

    def test_random_streams(self):
        for name in ("PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64"):
            for seed in (0, 42, 2**71):
                with self.subTest(name=name, seed=seed):
                    a, b = (getattr(m.random, name)(seed) for m in (np, ref))
                    self.same(a.random_raw(33), b.random_raw(33))
                    g, h = np.random.Generator(a), ref.random.Generator(b)
                    self.same(g.random((3, 4)), h.random((3, 4)), 0)
                    self.same(g.integers(-5, 20, size=9), h.integers(-5, 20, size=9))
                    if name != "SFC64":
                        self.same(a.jumped().random_raw(6), b.jumped().random_raw(6))
        for seed in (1, 23, 2500):
            a, b = (m.random.RandomState(seed) for m in (np, ref))
            self.same(a.standard_normal(12), b.standard_normal(12))
            self.same(a.bytes(9), b.bytes(9))

    def test_seeded_distributions(self):
        for method in ("standard_normal", "standard_exponential"):
            for dtype in ("f", "d"):
                with self.subTest(method=method, dtype=dtype):

                    def call(m):
                        return getattr(m.random.default_rng(42), method)(
                            128, dtype=dtype
                        )

                    self.same(call(np), call(ref), 0)
        for method, args in (
            ("normal", (1.0, 2.0)),
            ("gamma", (0.7,)),
            ("beta", (2.0, 4.0)),
            ("power", (2.0,)),
            ("chisquare", (3.0,)),
            ("weibull", (2.0,)),
            ("geometric", (0.2,)),
            ("poisson", (42.0,)),
        ):
            with self.subTest(method=method):

                def call(m):
                    return getattr(m.random.default_rng(42), method)(*args, size=128)

                self.same(call(np), call(ref), 2e-13)

    def test_masked_pairs_and_weights(self):
        def observe(m):
            a = m.ma.array([1.0, 2.0, 12.0, 9.0, 5.0], mask=[0, 1, 0, 0, 0])
            w = m.ma.array([2.0, 3.0, 5.0, 7.0, 11.0], mask=[0, 0, 1, 0, 0])
            return m.ma.average(a, weights=w), m.ma.cov(a, a[::-1]), m.ma.sum(a)

        self.same(observe(np), observe(ref))

    def test_masked_storage_semantics(self):
        def results(xp):
            a = xp.ma.array(
                [[1, 3], [2, 5]], mask=[[0, 1], [0, 0]], dtype="i2", fill_value=-7
            )
            xp.add(a, 2, out=a)
            b = a.T.astype("f8")
            rows = xp.ma.array(
                [(1, 3.0), (2, 5.0)], mask=[(0, 1), (0, 0)], dtype="i2,f8"
            )
            rows[1]["f1"] = 7.0
            view = rows.view([("left", "i2"), ("right", "f8")])
            return (
                a.data.tolist(),
                a.mask.tolist(),
                b.tolist(),
                b.strides,
                b.mask.strides,
                b.fill_value.dtype.str,
                view.data.tolist(),
                view.mask.tolist(),
                view.tolist(),
            )

        self.assertEqual(results(np), results(ref))

    def test_masked_boolean_assignment(self):
        def write(xp):
            a = xp.ma.array([1, 2, 3, 4], mask=[1, 0, 1, 0])
            a[a >= 3] = 9
            return a.data.tolist(), a.mask.tolist(), a.tolist()

        self.assertEqual(write(np), write(ref))

    def test_masked_arrays(self):
        def cases(m):
            ma = m.ma
            x = ma.array(
                [[1.0, 3.0, 5.0], [4.0, 8.0, 6.0]], mask=[[0, 1, 0], [1, 1, 0]]
            )
            return {
                "sum": lambda: x.sum(axis=0),
                "mean": lambda: x.mean(axis=1),
                "count": lambda: x.count(axis=1),
                "var": lambda: x.var(axis=1),
                "median": lambda: ma.median(x, axis=0),
                "average": lambda: ma.average(x, axis=1, weights=[1, 2, 3]),
                "sum_all": lambda: x.sum(),
                "concat": lambda: ma.concatenate((x, x.T[:2, :].T[:, 0:2]), axis=1),
                "where": lambda: ma.where(x > 2, x, -1),
                "masked_invalid": lambda: ma.masked_invalid([1.0, m.nan, m.inf]),
                "masked_inside": lambda: ma.masked_inside(x, 3, 6),
                "sqrt": lambda: ma.sqrt([-1.0, 0.0, 1.0]),
                "divide": lambda: ma.divide([2.0, -1.0], [0.0, 2.0]),
                "dot": lambda: ma.dot(x, x.T),
                "diff": lambda: ma.diff(x),
                "sort": lambda: ma.sort(x),
                "cumsum": lambda: ma.cumsum(x, axis=1),
                "compress": lambda: ma.compress_cols(x),
                "expand": lambda: ma.expand_dims(x, axis=1),
                "diag": lambda: ma.diag(x),
                "stack": lambda: ma.stack((x, -x)),
                "masked_all": lambda: ma.masked_all_like(x),
                "apply": lambda: ma.apply_along_axis(ma.sum, 1, x),
                "filled": lambda: x.filled(-10),
                "compressed": lambda: x.compressed(),
                "cov": lambda: ma.cov(
                    ma.array(
                        [[1.0, 2.0, 3.0], [2.0, 3.0, 1.0]], mask=[[0, 1, 0], [0, 1, 0]]
                    )
                ),
                "count_masked": lambda: ma.count_masked(x, axis=0),
            }

        left, right = cases(np), cases(ref)
        for name, call in left.items():
            with self.subTest(name=name), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                a, b = call(), right[name]()
                self.same(np.ma.getmaskarray(a), ref.ma.getmaskarray(b))
                self.same(np.ma.filled(a, 0), ref.ma.filled(b, 0))

    def test_nested_record_views(self):
        from importlib import import_module

        def observe(m):
            rf = import_module(m.__name__ + ".lib.recfunctions")
            dt = [("k", "u1"), ("xy", ">i4", (2,))]
            values = m.array([(1, [2, 3]), (4, [5, 6])], dtype=dt)
            view = rf.structured_to_unstructured(values[["xy"]][::-1])
            view[1, 0] = 12
            return (
                view.strides,
                m.shares_memory(values, view),
                view.tolist(),
                values.tobytes(),
            )

        self.assertEqual(observe(np), observe(ref))

    def test_records(self):
        def cases(m):
            from importlib import import_module

            rf = import_module(m.__name__ + ".lib.recfunctions")
            a = m.rec.fromarrays(([3, 2, 3], [4.0, 2.0, 7.0]), names="id,x")
            b = m.rec.fromrecords([(1, 5.0), (3, 8.0)], names="id,y")
            return {
                "fromarrays": lambda: a,
                "fromrecords": lambda: b,
                "append": lambda: rf.append_fields(a, "q", [1, 2, 3], usemask=False),
                "drop": lambda: rf.drop_fields(a, "id", usemask=False),
                "merge": lambda: rf.merge_arrays(([1, 2], [3.0, 5.0])),
                "rename": lambda: rf.rename_fields(a, {"id": "key"}),
                "require": lambda: rf.require_fields(
                    a, [("x", "f8"), ("missing", "i4")]
                ),
                "structured": lambda: rf.unstructured_to_structured(
                    m.arange(6).reshape(3, 2), names=["x", "y"]
                ),
                "unstructured": lambda: rf.structured_to_unstructured(a),
                "apply": lambda: rf.apply_along_fields(m.sum, a),
                "duplicates": lambda: rf.find_duplicates(m.ma.array(a), key="id"),
                "join": lambda: rf.join_by("id", a[:2], b, usemask=False),
                "stack": lambda: rf.stack_arrays([a, b], usemask=False),
            }

        left, right = cases(np), cases(ref)
        for name, call in left.items():
            with self.subTest(name=name):
                self.same(call(), right[name]())

    def test_read_reference_object_containers(self):
        a = ref.array([None, {"item": 12}, b"bytes", "文字"], dtype=object)
        for archive in (False, True):
            with self.subTest(archive=archive):
                buf = io.BytesIO()
                if archive:
                    ref.savez_compressed(buf, items=a)
                else:
                    ref.save(buf, a)
                buf.seek(0)
                with self.assertRaises(ValueError):
                    if archive:
                        with np.load(buf) as z:
                            z["items"]
                    else:
                        np.load(buf)
                buf.seek(0)
                if archive:
                    with np.load(buf, allow_pickle=True) as z:
                        restored = z["items"]
                else:
                    restored = np.load(buf, allow_pickle=True)
                self.assertEqual(restored.tolist(), a.tolist())
                self.assertEqual(restored.dtype, np.dtype(object))

    def test_masked_npy_path_and_stream(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory:
            for xp in (ref, np):
                a = xp.ma.array([1, 2, 3], mask=[False, True, False])
                with self.assertRaises(NotImplementedError):
                    xp.save(Path(directory) / "data.npy", a)
                stream = io.BytesIO()
                xp.save(stream, a)
                stream.seek(0)
                self.assertEqual(xp.load(stream).tolist(), [1, 2, 3])

    def test_compressed_npz_cross_read(self):
        for writer, reader in ((np, ref), (ref, np)):
            with self.subTest(writer=writer.__name__):
                data = io.BytesIO()
                a = writer.arange(12, dtype=">i2").reshape(3, 4).T
                b = writer.arange(12)[::-2]
                writer.savez_compressed(data, rows=a, values=b)
                data.seek(0)
                with reader.load(data) as archive:
                    self.assertEqual(archive.files, ["rows", "values"])
                    rows = archive["rows"]
                    self.assertEqual(rows.strides, a.strides)
                    self.assertEqual(rows.dtype.str, a.dtype.str)
                    self.assertEqual(rows.tobytes(), a.tobytes())
                    self.assertEqual(archive["values"].tolist(), b.tolist())
                self.assertFalse(data.closed)

    def test_text_records_and_complex_format(self):
        def observe(xp):
            src = ["name,amount,score", "apple,10,2.5", "pear,NA,3.75"]
            rows = xp.genfromtxt(
                src,
                names=True,
                dtype=None,
                delimiter=",",
                missing_values={"amount": "NA"},
                usemask=True,
                encoding="utf-8",
            )
            f = io.BytesIO()
            xp.savetxt(f, xp.array([1.25 - 2.5j, -3 + 4j]), fmt="%.3f")
            return rows.dtype.descr, rows.tolist(), rows.mask.tolist(), f.getvalue()

        self.assertEqual(observe(np), observe(ref))

    def test_text_reading_fields(self):
        lines = ['"one, two",1+2j,4', '"three",3+-4j,8']

        def read(m):
            return m.loadtxt(
                lines,
                dtype=[("key", "U10"), ("z", "c16"), ("q", "i2")],
                converters={-1: lambda s: int(s) + 1},
                delimiter=",",
                quotechar='"',
            )

        self.same(read(np), read(ref))

    def test_text_masks_and_npy(self):
        for m, other in ((np, ref), (ref, np)):
            with self.subTest(module=m.__name__):
                stream = io.BytesIO()
                a = m.asfortranarray(m.arange(15, dtype=">i2").reshape(3, 5))
                m.lib.format.write_array(stream, a, version=(2, 0))
                stream.seek(0)
                b = other.lib.format.read_array(stream)
                self.assertEqual(a.tolist(), b.tolist())
                self.assertEqual(a.strides, b.strides)
                text = io.StringIO("1,2,\n3,,4\n")
                x = m.genfromtxt(text, delimiter=",", usemask=True)
                self.assertEqual(x.tolist(), [[1.0, 2.0, None], [3.0, None, 4.0]])

    def test_string_conversions_and_shuffle(self):
        for code in "efFdD":
            for dest in ["U", "T"]:

                def observe(m):
                    x = m.array([0.1, m.finfo(code).max, m.nan], dtype=code)
                    return x.astype(dest).tolist()

                self.assertEqual(observe(np), observe(ref))
        for kind in ["default_rng", "RandomState"]:

            def permutation(m):
                rng = getattr(m.random, kind)(317)
                a = m.array(
                    ["foo", "hel", "élan", "x" * 25, "β", "🚎", " ", "q" * 30],
                    dtype="T",
                )
                rng.shuffle(a[::-2])
                return a.tolist(), float(rng.random())

            self.assertEqual(permutation(np), permutation(ref))

    def test_strings(self):
        for name in (
            "isalpha",
            "isdecimal",
            "isnumeric",
            "isspace",
            "islower",
            "isupper",
            "str_len",
            "isdigit",
            "isalnum",
            "istitle",
            "upper",
            "lower",
            "capitalize",
        ):
            with self.subTest(name=name):
                args = ["ab", "123", " ", "Hello"]
                self.same(
                    getattr(np.strings, name)(args), getattr(ref.strings, name)(args)
                )
