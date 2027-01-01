"""Run NumPy's floating-point and raw-stream data without a native oracle.

Use the expected IEEE bytes and per-row error budgets independently of
pcc_numpy.testing. These cases also run on machines without AVX.
"""

import csv
import struct
import unittest
from collections import defaultdict
from pathlib import Path

import pcc_numpy as np

ROOT = Path(__file__).with_name("upstream")


def samples():
    for path in sorted((ROOT / "_core/data").glob("umath-validation-set-*.csv")):
        name = path.stem.split("-")[-1]
        groups = defaultdict(list)
        with path.open() as f:
            rows = csv.reader(
                line for line in f if line.strip() and not line.startswith(("#", "$"))
            )
            next(rows)
            for kind, raw, expected, limit in rows:
                width = {"np.float32": 4, "np.float64": 8}[kind.strip()]
                groups[width].append((int(raw, 16), int(expected, 16), int(limit)))
        for width, group in groups.items():
            yield name, width, group


def failures(name, width, rows):
    raw = b"".join(bits.to_bytes(width, "little") for bits, _, _ in rows)
    x = np.frombuffer(raw, dtype="<f" + str(width))
    with np.errstate(all="ignore"):
        result = getattr(np, name)(x)
    if result.shape != x.shape or result.dtype != x.dtype:
        raise AssertionError((result.shape, result.dtype, x.shape, x.dtype))
    got = result.tobytes()
    sign = 1 << (width * 8 - 1)
    inf = 0x7F800000 if width == 4 else 0x7FF0000000000000

    def rank(bits):
        return sign - bits if bits >= sign else bits

    for i, (value, expected, limit) in enumerate(rows):
        actual = int.from_bytes(got[i * width : i * width + width], "little")
        if actual == expected:
            continue
        a, b = actual & (sign - 1), expected & (sign - 1)
        if a > inf and b > inf:
            continue
        ulps = abs(rank(actual) - rank(expected))
        if a >= inf or b >= inf or ulps > limit:
            x = struct.unpack(
                "<f" if width == 4 else "<d", value.to_bytes(width, "little")
            )[0]
            yield (ulps, x, hex(expected), hex(actual), limit)


class ReferenceVectors(unittest.TestCase):
    def test_transcendentals(self):
        cases = 0
        for name, width, rows in samples():
            cases += len(rows)
            with self.subTest(operation=name, width=width):
                errors = list(failures(name, width, rows))
                if errors:
                    self.fail(
                        f"{len(errors)}/{len(rows)} outside tolerance, worst {max(errors)}"
                    )
        self.assertEqual(cases, 26610)

    def test_random_raw(self):
        names = {
            name.lower(): name
            for name in ("PCG64", "PCG64DXSM", "SFC64", "MT19937", "Philox")
        }
        paths = sorted((ROOT / "random/data").glob("*-testset-*.csv"))
        self.assertEqual(len(paths), 10)
        for path in paths:
            with self.subTest(path=path.name), path.open() as f:
                lines = csv.reader(f)
                gen = getattr(np.random, names[path.stem.split("-")[0]])(
                    int(next(lines)[1], 16)
                )
                expected = [int(v, 16) for _, v in lines]
                self.assertEqual(len(expected), 1000)
                self.assertEqual(gen.random_raw(len(expected)).tolist(), expected)


class ArrayRegressions(unittest.TestCase):
    def test_object_fields_share_references(self):
        token = object()
        a = np.zeros(3, dtype=[("n", "i4"), ("obj", object)])
        a["obj"][1] = token
        a[::-1]["n"][0] = 12
        self.assertIs(a[1][1], token)
        self.assertEqual(a[2][0], 12)
        self.assertIs(a.copy()["obj"][1], token)
        ragged = [1, [2, 3]]
        self.assertIs(np.array(ragged, dtype=object)[1], ragged[1])

    def test_half_spacing_and_subnormal_rounding(self):
        # Binary16 spacing uses the next value toward positive infinity.
        self.assertEqual(float(np.spacing(np.float16(-1))), 2.0**-11)
        with np.errstate(all="raise"):
            f = np.float16
            self.assertEqual(float(f(2**-14) / f(1024)), 2**-24)
            self.assertRaises(FloatingPointError, np.divide, f(2**-14 + 2**-24), f(2))
            self.assertRaises(FloatingPointError, np.spacing, f(65504))
            self.assertRaises(FloatingPointError, np.divide, f(np.inf), f(np.inf))

    def test_mask_bytes_and_strides(self):
        raw = np.array([0, 2, 128, 255, 0, 0, 1, 0, 33, 0], dtype="u1")
        mask = raw.view(bool)
        self.assertEqual(np.packbits(mask).tolist(), [114, 128])
        self.assertEqual(np.packbits(mask, bitorder="little").tolist(), [78, 1])
        self.assertEqual(np.packbits(mask[::-1]).tolist(), [83, 128])

    def test_shape_limits(self):
        import sys

        with self.assertRaises(ValueError):
            np.empty((sys.maxsize, 2), dtype="u1")
        a = np.zeros((2,) * 6)
        ix = np.ix_(*([np.zeros(2048, dtype="i1")] * 6))
        with self.assertRaises(ValueError):
            a[ix] = 0

    def test_small_and_distant_roots(self):
        roots = np.polynomial.polynomial.polyroots([1e20, -1, -1e20, 1])
        self.assertAlmostEqual(float(roots[0]), -1.0, places=11)
        self.assertAlmostEqual(float(roots[1]), 1.0, places=11)
        self.assertAlmostEqual(float(roots[2]) / 1e20, 1.0, places=14)

    def test_extended_fft_preserves_bits_below_double(self):
        from pcc_numpy._extended import _pack, decode
        from pcc_numpy.fft._wide import transform

        for precision in (63, 112):
            with self.subTest(precision=precision):
                scale = 1 << precision
                x = decode(_pack(scale + 1, scale, precision), precision)
                y = transform([x, 0, 0, 0, 0, 0, 0], True, None, {}, precision)
                self.assertTrue(
                    all(v.real.as_integer_ratio() == (scale + 1, scale) for v in y)
                )
                z = transform(y, False, None, {}, precision)
                self.assertEqual(z[0].real.as_integer_ratio(), (scale + 1, scale))
                self.assertTrue(all(abs(v) < 2**-precision for v in z[1:]))

    def test_scalar_and_array_integer_overflow(self):
        with np.errstate(over="raise"):
            with self.assertRaises(FloatingPointError):
                np.uint8(100) + 200
            self.assertEqual((np.array([100], dtype="u1") + 200).tolist(), [44])
        self.assertIs(type(np.uint64(10) > -1), np.bool_)
