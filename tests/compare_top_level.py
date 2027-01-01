"""Behavior checks for the remaining top-level exports against NumPy 2.4.4."""

import io
from pathlib import Path
import tempfile
import unittest
import warnings

import numpy as ref
import pcc_numpy as np


class TopLevelComparison(unittest.TestCase):
    def check(self, actual, expected, tol=2e-12):
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for x, y in zip(actual, expected):
                self.check(x, y, tol)
            return
        a, b = np.asarray(actual), ref.asarray(expected)
        self.assertEqual(a.shape, b.shape)
        self.assertEqual(a.dtype.str, b.dtype.str)
        if b.dtype.kind in "MmV":
            self.assertEqual(a.dtype.descr, b.dtype.descr)
            self.assertEqual(a.tobytes(), b.tobytes())
        elif b.dtype.kind in "fc":
            ref.testing.assert_allclose(a.tolist(), b.tolist(), rtol=tol, atol=tol)
        else:
            self.assertEqual(a.tolist(), b.tolist())

    def compare(self, cases):
        for name, call in cases.items():
            with self.subTest(name=name), warnings.catch_warnings():
                warnings.simplefilter(
                    "ignore", (PendingDeprecationWarning, DeprecationWarning)
                )
                self.check(call(np), call(ref))

    def test_exports(self):
        self.assertEqual(ref.__version__, "2.4.4")
        expected = 499 if ref.dtype(ref.longdouble).itemsize == 16 else 497
        self.assertEqual(len(np.__all__), expected)
        self.assertCountEqual(np.__all__, ref.__all__)
        for name in ref.__all__:
            with self.subTest(name=name):
                a, b = getattr(np, name), getattr(ref, name)
                self.assertEqual(callable(a), callable(b))
                self.assertEqual(isinstance(a, type), isinstance(b, type))
        self.assertEqual(np.typecodes, ref.typecodes)
        self.assertEqual(np.sctypeDict.keys(), ref.sctypeDict.keys())
        self.assertEqual(len(np.ScalarType), len(ref.ScalarType))
        for name in ("e", "euler_gamma", "little_endian"):
            self.assertEqual(getattr(np, name), getattr(ref, name))
        self.assertEqual(
            np.__array_namespace_info__().capabilities(),
            ref.__array_namespace_info__().capabilities(),
        )

    def test_platform_long_double(self):
        for code in ("g", "G"):
            a, b = np.dtype(code), ref.dtype(code)
            with self.subTest(code=code):
                self.assertEqual(a.name, b.name)
                self.assertEqual(a.str, b.str)
                self.assertEqual(a.alignment, b.alignment)
                self.assertEqual(a.itemsize, b.itemsize)
                self.assertEqual(np.finfo(a).nmant, ref.finfo(b).nmant)
                if a.itemsize > (8 if code == "g" else 16):
                    self.assertIs(getattr(np, a.name), a.type)
                    self.assertIs(np.sctypeDict[a.name], a.type)
                values = [-0.0, 1.125, -3.75, 1e200, 1e-250]
                if code == "G":
                    values = [complex(x, -0.25) for x in values]
                for prefix in ("<", ">"):
                    x = np.array(values, dtype=prefix + code)
                    y = ref.array(values, dtype=prefix + code)
                    ref.testing.assert_array_equal(
                        ref.frombuffer(x.tobytes(), dtype=y.dtype), y
                    )
                    self.check(np.frombuffer(y.tobytes(), dtype=x.dtype), y)
        eps = np.finfo(np.longdouble).eps
        for code in ("g", "G"):
            x = np.array([1], dtype=code)
            delta = ((x + eps) - x)[0]
            self.assertEqual(delta, eps)
            self.assertEqual((x + eps / 2)[0], 1)
        if ref.dtype("g").itemsize == 16:
            x = np.array(["1.000000000000000001"], dtype="g")
            self.assertGreater(x[0], 1.0)
            ref.testing.assert_array_equal(
                ref.frombuffer(x.tobytes(), dtype="g"),
                ref.array(["1.000000000000000001"], dtype="g"),
            )

    def test_shape_and_layout(self):
        for name in (
            "asarray",
            "asanyarray",
            "ascontiguousarray",
            "asfortranarray",
            "copy",
            "require",
        ):
            for order in ("C", "F"):

                def convert(m):
                    a = (
                        m.arange(24)
                        .reshape(2, 3, 4, order=order)
                        .transpose(1, 0, 2)[:, ::-1]
                    )
                    return getattr(m, name)(a)

                with self.subTest(name=name, order=order):
                    a, b = convert(np), convert(ref)
                    self.check(a, b)
                    self.assertEqual(a.strides, b.strides)
        self.compare(
            {
                "isfortran": lambda m: m.isfortran(m.arange(12).reshape(3, 4).T),
                "concat": lambda m: m.concat(([1, 2], [3, 4]), axis=None),
                "permute_dims": lambda m: m.permute_dims(
                    m.arange(12).reshape(2, 2, 3), (2, 0, 1)
                ),
                "repeat": lambda m: m.repeat([[2, 4, 6], [3, 5, 7]], [0, 2, 1], axis=1),
                "tile": lambda m: m.tile([[2], [4]], (2, 1, 3)),
                "resize": lambda m: m.resize([0, 2, 4], (2, 4)),
                "block": lambda m: m.block([[m.eye(2), m.ones((2, 1))], [m.arange(3)]]),
                "delete": lambda m: m.delete(
                    m.arange(12).reshape(3, 4), [False, True, False], axis=0
                ),
                "insert": lambda m: m.insert(
                    m.arange(6).reshape(2, 3), [1, 1, 3], [9, 7, 8], axis=1
                ),
                "fromiter": lambda m: m.fromiter(
                    (i * i for i in range(5)), dtype="i2", count=4
                ),
                "subarray": lambda m: m.fromiter([(1, 2), (3, 4)], "2i4"),
                "subarray_shape": lambda m: m.fromiter(
                    [[[1], [2]], [[3], [4]]], "(2,1)f8"
                ),
                "append": lambda m: m.append([[1, 2]], [[3, 4]], axis=0),
                "roll": lambda m: m.roll(m.arange(12).reshape(3, 4), (1, -2), (0, 1)),
                "row_stack": lambda m: m.row_stack(([1, 2], [3, 4])),
                "meshgrid": lambda m: m.meshgrid(
                    [1, 3], [2, 4, 5], [6], indexing="ij", sparse=True
                ),
                "trim_zeros": lambda m: m.trim_zeros(
                    m.array([[0, 0, 0], [0, 1, 2], [0, 0, 0]])
                ),
            }
        )

    def test_errors(self):
        for call in (
            lambda m: m.trim_zeros([[0, 0], [1, 0]]),
            lambda m: m.asarray_chkfinite([1, m.inf]),
            lambda m: m.broadcast([1, 2], [1, 2, 3]),
            lambda m: m.nditer(m.array([])),
            lambda m: m.quantile([1, 2], 1.1),
            lambda m: m.bincount([-1, 2]),
            lambda m: m.histogram([2, 3], [1, 3, 2]),
            lambda m: m.busday_offset("2024-03-03", 1),
            lambda m: m.frombuffer(b"abc", dtype="i4"),
            lambda m: m.loadtxt(io.StringIO("1 2\n3 4 5")),
            lambda m: m.setbufsize(17),
        ):
            with self.subTest(line=call.__code__.co_firstlineno):
                with self.assertRaises(Exception) as err:
                    call(ref)
                with self.assertRaises(type(err.exception)):
                    call(np)

    def test_iteration(self):
        def nested(m):
            outer, inner = m.nested_iters(m.arange(12).reshape(2, 3, 2), [[1], [0, 2]])
            return [[i.item() for i in inner] for _ in outer]

        def iteration(m):
            t = m.nditer(m.arange(6).reshape(2, 3).T, flags=["multi_index"])
            return [(t.multi_index, x.item()) for x in t]

        for fn in (
            iteration,
            nested,
            lambda m: list(m.broadcast([[1], [2]], [4, 5, 6])),
        ):
            self.assertEqual(fn(np), fn(ref))
        self.compare(
            {
                "vectorize": lambda m: m.vectorize(lambda x, y: (x + y, x > y))(
                    [1, 4], [[3], [2]]
                ),
                "signature": lambda m: m.vectorize(
                    lambda x: x.sum(), signature="(n)->()"
                )(m.arange(12).reshape(4, 3)),
            }
        )

    def test_numeric_helpers(self):
        x = [-1.2, 0, 2.5, 3.011]
        z = [1, 2 + 1j, -1j]
        self.compare(
            {
                "array_equiv": lambda m: m.array_equiv([1, 2], [[1, 2], [1, 2]]),
                "iscomplex": lambda m: m.iscomplex(z),
                "isreal": lambda m: m.isreal(z),
                "isneginf": lambda m: m.isneginf([-m.inf, 0, m.nan, m.inf]),
                "isposinf": lambda m: m.isposinf([-m.inf, 0, m.nan, m.inf]),
                "real_if_close": lambda m: m.real_if_close([1, 2 + 1e-16j]),
                "nan_to_num": lambda m: m.nan_to_num(
                    [complex(m.nan, 3), complex(-m.inf, m.inf)],
                    nan=1,
                    posinf=2,
                    neginf=-2,
                ),
                "fix": lambda m: m.fix(x),
                "round": lambda m: m.round(m.array([1.25, 2.55, 4.22], dtype="f4"), 1),
                "around": lambda m: m.around([15, 25, 35], -1),
                "clip": lambda m: m.clip(x, [0, 0, 0, 1], 2),
                "angle": lambda m: m.angle(z, deg=True),
                "asarray_chkfinite": lambda m: m.asarray_chkfinite(x),
                "piecewise": lambda m: m.piecewise(
                    m.array(x), [m.array(x) < 0], [lambda t: -t, 2]
                ),
                "cross": lambda m: m.cross([[1, 2, 3], [3, 4, 5]], [2, 3, 4]),
                "diff": lambda m: m.diff([[2, 3, 4], [3, 5, 9]], 2, prepend=0),
                "ediff1d": lambda m: m.ediff1d(x, to_begin=[8, 9], to_end=1),
                "gradient": lambda m: m.gradient(
                    m.arange(12).reshape(3, 4) ** 2, [0, 1, 4], 2, edge_order=2
                ),
                "trapezoid": lambda m: m.trapezoid([x, x], x=[4, 1, 0, -1]),
                "unwrap": lambda m: m.unwrap([0, 90, 200, -70, 30], period=360),
                "linspace": lambda m: m.linspace(
                    [1, -2], [4, 2], 6, axis=-1, retstep=True
                ),
                "logspace": lambda m: m.logspace(1, 4, 5, endpoint=False, base=2),
                "geomspace": lambda m: m.geomspace(-1, -1000, 7),
                "interp": lambda m: m.interp(
                    [-1, 0, 1, 4, 7], [0, 2, 4], [1 + 2j, -3j, 3], period=6
                ),
                "vander": lambda m: m.vander([1, 2, 3], 4, increasing=True),
                "sinc": lambda m: m.sinc(x),
                "i0": lambda m: m.i0([-50, 0, 3, 11]),
                "kaiser": lambda m: m.kaiser(10, 5),
                **{
                    name: lambda m, name=name: getattr(m, name)(8)
                    for name in ("bartlett", "blackman", "hamming", "hanning")
                },
            }
        )
        for name in ("correlate", "convolve"):
            for mode in ("full", "valid", "same"):

                def fn(m):
                    return getattr(m, name)([1 + 2j, 2], [0, 1j, 2 + 3j, 5], mode)

                with self.subTest(name=name, mode=mode):
                    self.check(fn(np), fn(ref))
        self.assertEqual(np.mintypecode("ifd"), ref.mintypecode("ifd"))
        self.assertEqual(np.typename("d"), ref.typename("d"))
        self.assertIs(np.common_type(np.array([1]), np.array([1j])), np.complex128)

    def test_pad(self):
        for mode in (
            "constant",
            "edge",
            "median",
            "mean",
            "maximum",
            "minimum",
            "symmetric",
            "reflect",
            "wrap",
            "linear_ramp",
        ):
            opts = {"reflect_type": "odd"} if mode in ("symmetric", "reflect") else {}
            with self.subTest(mode=mode):

                def pad(m):
                    return m.pad(
                        m.arange(6).reshape(2, 3), ((3, 1), (2, 4)), mode, **opts
                    )

                self.check(pad(np), pad(ref))

    def test_function_base_edges(self):
        for xp in (np, ref):
            with self.assertRaises(AttributeError):
                xp.insert([1, 2, 3], [True, False, True], 9)
        self.compare(
            {
                "kaiser_empty": lambda m: m.kaiser(m.longdouble(0), 0),
                "complex_interp": lambda m: m.interp(
                    [0.25, 0.5, 0.75], [0, 1], [1 + 2j, 3 - 1j]
                ),
                "extended_bool_insert": lambda m: m.insert(
                    [1, 2, 3], m.array([True, False, True, True]), 9
                ),
                "weighted_average": lambda m: m.average(
                    m.arange(24).reshape(2, 3, 4),
                    axis=(2, 0),
                    weights=m.arange(1, 9).reshape(4, 2),
                    returned=True,
                ),
                "nanquantile": lambda m: m.nanquantile(
                    [[2, m.nan, 4], [3, 7, 5]], [0.25, 0.75], axis=1, method="weibull"
                ),
                "nanpercentile": lambda m: m.nanpercentile(
                    [2, m.nan, 4],
                    [0, 50, 100],
                    weights=[2, 1, 3],
                    method="inverted_cdf",
                ),
                "object_vectorize": lambda m: m.vectorize(
                    lambda x: [x, x + 1], otypes=[object]
                )([1, 2]),
            }
        )

    def test_statistics(self):
        x = [[1, 8, 2, 4], [0, 5, 2, 3]]
        self.compare(
            {
                "cov": lambda m: m.cov(
                    x, fweights=[1, 2, 1, 3], aweights=[0.3, 1, 1, 0.5], ddof=1
                ),
                "corrcoef": lambda m: m.corrcoef(x),
                "bincount": lambda m: m.bincount(
                    [0, 1, 1, 4], weights=[1, 3, 4, 2], minlength=6
                ),
                "histogram": lambda m: m.histogram(
                    x, bins=[0, 1, 2, 4, 8], density=True
                ),
                "histogram2d": lambda m: m.histogram2d(*x, bins=(3, 4)),
                "histogramdd": lambda m: m.histogramdd(
                    m.array(x).T, bins=(3, 2), density=True, weights=[1, 2, 3, 4]
                ),
                "nanquantile": lambda m: m.nanquantile(
                    [[1, m.nan], [3, 5]], [0.25, 0.75], axis=0, keepdims=True
                ),
                "nanpercentile": lambda m: m.nanpercentile([m.nan, 4, 5, 3], 50),
                "percentile_float32": lambda m: m.percentile(
                    m.array(x, dtype="f4"), [25, 50], axis=0
                ),
                "percentile": lambda m: m.percentile(x, [25, 50], axis=1),
                "weighted": lambda m: m.quantile(
                    x, [0.2, 0.6], axis=1, method="inverted_cdf", weights=[1, 2, 1, 3]
                ),
            }
        )
        for method in (
            "inverted_cdf",
            "averaged_inverted_cdf",
            "closest_observation",
            "interpolated_inverted_cdf",
            "hazen",
            "weibull",
            "linear",
            "median_unbiased",
            "normal_unbiased",
            "lower",
            "higher",
            "midpoint",
            "nearest",
        ):

            def quant(m):
                return m.quantile(
                    x,
                    [0, 0.125, 0.2, 0.375, 0.5, 0.75, 1],
                    axis=-1,
                    method=method,
                    keepdims=True,
                )

            with self.subTest(method=method):
                self.check(quant(np), quant(ref))
        for bins in (
            "auto",
            "fd",
            "doane",
            "rice",
            "scott",
            "sqrt",
            "sturges",
            "stone",
        ):
            with self.subTest(bins=bins):
                self.check(
                    np.histogram_bin_edges(x, bins), ref.histogram_bin_edges(x, bins)
                )

    def test_polynomials(self):
        p, q = [3.0, -2.0, 1.0], [1.0, 3.0]
        self.compare(
            {
                "polyder": lambda m: m.polyder(p, 2),
                "polyint": lambda m: m.polyint(p, 2, [5, -2]),
                "polyadd": lambda m: m.polyadd(p, q),
                "polysub": lambda m: m.polysub(q, p),
                "polymul": lambda m: m.polymul(p, q),
                "polydiv": lambda m: m.polydiv(p, q),
                "polyval": lambda m: m.polyval(p, [1, 2, 3]),
                "poly": lambda m: m.poly([[1, 2], [3, 4]]),
                "roots": lambda m: m.sort_complex(m.roots([1, -6, 11, -6])),
                "polyfit": lambda m: m.polyfit(
                    [0, 1, 2, 3, 4], [2, 3, 4, 8, 11], 2, cov=True
                ),
                "multifit": lambda m: m.polyfit(
                    [0, 1, 2, 3], [[1, 2], [2, 3], [3, 4], [4, 5]], 1
                ),
                "complexfit": lambda m: m.polyfit([1, 2, 3], [3j, 4j, 1.0], 1),
                "poly1d": lambda m: (m.poly1d(p) * m.poly1d(q) + 1).coeffs,
            }
        )

    def test_dates_and_classes(self):
        days = ["2024-02-29", "2024-03-01", "2024-03-04", "2024-03-10"]

        def cal(m):
            return m.busdaycalendar(
                weekmask="Mon Tue Wed Thu Fri",
                holidays=["2024-03-01", "2024-03-03", "NaT"],
            )

        def records(m):
            r = m.recarray(3, dtype=[("x", "i4"), ("y", "f8")])
            r.x = [1, 2, 3]
            r.y = 0.5
            self.assertIsInstance(r[1], m.record)
            r[1].y = 9
            return r

        self.compare(
            {
                "datetime_as_string": lambda m: m.datetime_as_string(
                    m.array(days, dtype="M8[D]"), unit="s"
                ),
                "holidays": lambda m: cal(m).holidays,
                "is_busday": lambda m: m.is_busday(days, busdaycal=cal(m)),
                "busday_offset": lambda m: m.busday_offset(
                    days, [1, 2, -1, -4], roll="modifiedfollowing", busdaycal=cal(m)
                ),
                "busday_count": lambda m: m.busday_count(
                    days, days[::-1], busdaycal=cal(m)
                ),
                "matrix": lambda m: (m.matrix("1 2;3 5") * m.asmatrix([[2], [4]])).A,
                "bmat": lambda m: m.bmat([[m.eye(2), m.ones((2, 1))]]).A,
                "recarray": records,
            }
        )

    def test_binary_interchange(self):
        with tempfile.TemporaryDirectory() as root:
            for writer, reader in ((np, ref), (ref, np)):
                for kind in ("save", "savez", "savez_compressed"):
                    with self.subTest(writer=writer.__name__, kind=kind):
                        a = writer.asfortranarray(
                            writer.arange(12, dtype=">i4").reshape(3, 4)
                        )
                        target = io.BytesIO()
                        getattr(writer, kind)(target, a)
                        target.seek(0)
                        if kind == "save":
                            b = reader.load(target)
                        else:
                            with reader.load(target) as z:
                                self.assertEqual(z.files, ["arr_0"])
                                b = z["arr_0"]
                        self.assertEqual(a.dtype.str, b.dtype.str)
                        self.assertEqual(a.strides, b.strides)
                        self.assertEqual(a.tolist(), b.tolist())
                path = Path(root) / "array.bin"
                data = writer.memmap(path, dtype="<i2", mode="w+", shape=(2, 3))
                data[:] = [[1, 2, 3], [4, 5, 6]]
                data.flush()
                del data
                self.assertEqual(
                    reader.fromfile(path, dtype="<i2", offset=2, count=3).tolist(),
                    [2, 3, 4],
                )

    def test_text_and_buffers(self):
        self.compare(
            {
                "fromstring": lambda m: m.fromstring("1, -2.5, 3", sep=","),
                "frombuffer": lambda m: m.frombuffer(
                    b"xx\x00\x02\x01\x00", ">u2", offset=2
                ),
                "loadtxt": lambda m: m.loadtxt(
                    io.StringIO("1,2,3\n# row\n4,5,6\n"),
                    delimiter=",",
                    usecols=(2, 0),
                    unpack=True,
                ),
                "genfromtxt": lambda m: m.genfromtxt(
                    io.StringIO("id,rate\n3,4.2\n5,\n"),
                    names=True,
                    dtype=None,
                    delimiter=",",
                    filling_values=-1,
                ),
                "fromregex": lambda m: m.fromregex(
                    io.StringIO("1 2.5\n3 4.0"),
                    r"(\d+) ([\d.]+)",
                    [("id", "i4"), ("x", "f8")],
                ),
            }
        )

        def text(m):
            buf = io.StringIO()
            m.savetxt(buf, [[1, 2], [3, 4]], fmt="%.2f", delimiter=",", header="x,y")
            return buf.getvalue()

        self.assertEqual(text(np), text(ref))

    def test_formatting(self):
        def strings(m):
            a = m.array([[1.25, 2.0], [10.0, -4.0]])
            with m.printoptions(precision=2, suppress=True):
                return (
                    m.array_repr(a),
                    m.array_str(a),
                    m.array2string(a, separator=", "),
                    m.format_float_positional(1.237, precision=2),
                    m.format_float_scientific(0.0012, exp_digits=3),
                )

        self.assertEqual(strings(np), strings(ref))
        for dt in ("f2", "f4", "f8"):
            for x in (0.0, -0.0, 1.1, 2.125, 0.0002, 123.375):
                with self.subTest(dtype=dt, value=x):
                    a, b = np.array([x], dtype=dt), ref.array([x], dtype=dt)
                    self.assertEqual(np.array_repr(a), ref.array_repr(b))
                    for fmt in ("format_float_positional", "format_float_scientific"):
                        self.assertEqual(
                            getattr(np, fmt)(a[0]), getattr(ref, fmt)(b[0])
                        )

    def test_namespaces(self):
        self.compare(
            {
                "char": lambda m: m.char.upper(["one", "two"]),
                "strings": lambda m: m.strings.add(["a", "bc"], "z"),
                "emath": lambda m: m.emath.sqrt([-1.0, 4.0]),
            }
        )
        for seed in (0, 42, 10000):
            a, b = np.random.default_rng(seed), ref.random.default_rng(seed)
            self.check(a.random(4), b.random(4), 0)
            self.check(a.integers(-3, 30, size=11), b.integers(-3, 30, size=11))
            self.check(
                np.random.RandomState(seed).rand(5),
                ref.random.RandomState(seed).rand(5),
                0,
            )

    def test_dlpack_export_and_release(self):
        import gc
        import weakref

        for dtype in ("i4", "u1", "c16", "f8", "?"):
            with self.subTest(dtype=dtype):
                a = np.arange(12).astype(dtype).reshape(3, 4)[:, ::-1]
                holder = weakref.ref(a)
                b = ref.from_dlpack(a)
                self.assertEqual(b.strides, a.strides)
                self.assertEqual(b.tolist(), a.tolist())
                b[0, 0] = 0
                self.assertEqual(a.item(0, 0), 0)
                del a
                gc.collect()
                self.assertIsNotNone(holder())
                del b
                gc.collect()
                self.assertIsNone(holder())

    def test_dlpack_keeps_exporter_alive(self):
        a = ref.arange(12, dtype="f8").reshape(3, 4)[:, ::-1]
        b = np.from_dlpack(a)
        self.assertEqual(b.flags.writeable, ref.from_dlpack(a).flags.writeable)
        self.assertEqual(b.strides, a.strides)
        a[0, 1] = 58
        expected = a.copy()
        del a
        self.check(b, expected)
