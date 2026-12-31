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

    def test_descriptor_classes(self):
        self.assertEqual(set(np.dtypes.__all__), set(ref.dtypes.__all__))
        for code in CODES + "qQOSUVTMm":
            with self.subTest(code=code):
                self.assertEqual(
                    type(np.dtype(code)).__name__, type(ref.dtype(code)).__name__
                )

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
