"""Standalone tests for storage, ufunc iteration, reductions and their boundaries."""

import unittest

import pcc_numpy as np


class DTypes(unittest.TestCase):
    def test_scaled_double_storage(self):
        from pcc_numpy._core._multiarray_umath import _get_sfloat_dtype

        scaled = _get_sfloat_dtype()
        data = np.array([1.0, 2.0, 3.0])
        a = data.view(scaled(3.0))
        self.assertEqual(a.tolist(), [3.0, 6.0, 9.0])
        a[1] = -12.0
        self.assertEqual(data.tolist(), [1.0, -4.0, 3.0])
        b = a[::-1].astype(scaled(-2.0))
        self.assertEqual(b.view(float).tolist(), [-4.5, 6.0, -1.5])
        self.assertEqual((a * b).dtype.get_scaling(), -6.0)
        self.assertEqual((a * b).view(float).tolist(), [-4.5, -24.0, -4.5])
        with self.assertRaises(TypeError):
            a.astype(scaled(1.0e-320))
        self.assertEqual(np.hypot(3.0e-323, 4.0e-323), 5.0e-323)
        unit = 2.0**720
        self.assertEqual(np.hypot(3 * unit, 4 * unit), 5 * unit)

    def test_empty_mean_warnings_and_masked_groups(self):
        import warnings

        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            a = np.ma.array(
                [[1.0, 2.0], [3.0, 4.0]], mask=[[True, False], [True, False]]
            )
            for func in (np.mean, np.std, np.var):
                self.assertEqual(func(a, axis=0).mask.tolist(), [True, False])
            self.assertEqual(seen, [])
            np.mean(np.array([], dtype=float))
            self.assertTrue(
                any("Mean of empty slice" in str(record.message) for record in seen)
            )

    def test_finfo_preserves_component_precision(self):
        for code in "efdgFDG":
            info = np.finfo(code)
            for key in (
                "eps",
                "epsneg",
                "tiny",
                "smallest_subnormal",
                "smallest_normal",
            ):
                self.assertIs(type(getattr(info, key)), info.dtype.type)
            value = 1 + info.eps
            self.assertGreater(value, 1)
            self.assertEqual(np.asarray([value])[0], value)
            self.assertEqual(info.dtype.type(str(value)), value)

    def test_promotion_and_broadcast_iterators(self):
        dt = np.dtype("i4", metadata={"unit": "mm"})
        self.assertIs(np.promote_types(dt, dt), dt)
        self.assertIsNone(np.promote_types(dt, np.dtype("i4")).metadata)
        self.assertEqual(dt.newbyteorder().metadata, dt.metadata)
        self.assertFalse(np.can_cast("i4,i4", "i4", casting="unsafe"))
        a = np.arange(2).reshape(2, 1)
        b = np.arange(3)
        pair = np.broadcast(a, b)
        first, second = pair.iters
        self.assertIs(first.base, a)
        self.assertEqual(len(first), 6)
        self.assertEqual(first[:].tolist(), [0, 0, 0, 1, 1, 1])
        next(pair)
        self.assertEqual((first.coords, second.coords), ((0, 1), (0,)))
        pair.reset()
        self.assertIs(pair.iters[0], first)
        self.assertEqual(first.index, 0)
        first[1] = 7
        self.assertEqual(a.tolist(), [[7], [1]])

    def test_numeric_limits_and_masks(self):
        values = np.array([-1, 0, 1], np.int32)
        np.testing.assert_array_equal(
            np.clip(values, -(2**320), 2**320), values, strict=True
        )
        a = np.ma.array([[1.0, 2.0], [4.0, 3.0]], mask=[[True, False], [True, False]])
        avg = np.mean(a, axis=0, keepdims=True)
        self.assertEqual(avg.mask.tolist(), [[True, False]])
        self.assertEqual(
            np.var(a, axis=0, mean=avg, keepdims=True).filled(0).tolist(), [[0.0, 0.25]]
        )
        with np.errstate(all="raise"):
            for cls in (np.float64, np.complex64, np.clongdouble):
                with self.assertRaises(FloatingPointError):
                    cls(0) * cls(np.inf)
        self.assertTrue(np.isclose(np.float32(1), 1.0 - 2**-52, atol=0, rtol=0))
        self.assertFalse(
            np.isclose(np.float32(1), np.float64(1.0 - 2**-52), atol=0, rtol=0)
        )

    def test_structured_layout_and_field_ownership(self):
        import ctypes

        class Row(ctypes.Structure):
            _fields_ = [("tag", ctypes.c_char), ("data", ctypes.c_double * 2)]

        layout = np.dtype(Row)
        self.assertEqual(layout.itemsize, ctypes.sizeof(Row))
        self.assertEqual(layout.fields["data"][1], Row.data.offset)
        self.assertEqual(layout["data"].shape, (2,))
        a = np.ones(2, dtype=[(("coordinate", "xy"), "<i4", 2)])
        self.assertEqual(a.dtype.names, ("xy",))
        self.assertEqual(a.dtype["coordinate"], a.dtype["xy"])
        self.assertEqual(a.nbytes, 16)
        view = a.item(0)[0]
        own = a.astype(object)[0][0]
        view[0] = 7
        self.assertEqual(a["xy"].tolist(), [[7, 1], [1, 1]])
        self.assertEqual(own.tolist(), [1, 1])
        self.assertIsNone(own.base)
        with self.assertRaises(TypeError):
            np.dtype({"names": ["x", "y"], "formats": ["O", "i2"], "offsets": [0, 1]})

    def test_exact_casts(self):
        a = np.array([1.0, 2.0, 3.0], dtype=">d")
        self.assertEqual(a[::-1].astype("i2", casting="same_value").tolist(), [3, 2, 1])
        for values, kind in [
            ([1.5], "i4"),
            ([1 + 2j], "f4"),
            ([257], "B"),
            ([2**53 + 1], "d"),
            ([np.inf], "i8"),
        ]:
            with self.assertRaises(ValueError):
                np.array(values).astype(kind, casting="same_value")
        self.assertTrue(np.isnan(np.array([None], dtype="f8")[0]))

    def test_weighted_histogram_and_array_pickle(self):
        import pickle
        from decimal import Decimal

        counts, _ = np.histogram(
            [1, 2], bins=[0, 2, 3, 4], weights=[Decimal("1.25"), Decimal("0.5")]
        )
        self.assertEqual(counts.tolist(), [Decimal("1.25"), Decimal("0.5"), 0])
        chars = np.char.array(["ab", "cd"], itemsize=2)
        self.assertEqual(pickle.loads(pickle.dumps(chars, 4)).tolist(), chars.tolist())
        bad = type("MissingType", (), {"__array_interface__": {}})
        self.assertRaises(ValueError, np.array, [bad()])

    def test_record_pointer_ownership(self):
        import ctypes
        import sys

        obj = object()
        records = np.array([(17, obj)], dtype="i,O")
        ptr = records.ctypes.data
        offset = records.dtype.fields["f1"][1]
        self.assertIs(records[0]["f1"], obj)
        ctypes.memset(ptr + offset, 0, np.dtype(object).itemsize)
        self.assertIsNone(records[0]["f1"])
        self.assertEqual(records[0]["f0"], 17)
        records["f1"][0] = obj
        self.assertIs(records[0]["f1"], obj)
        # Unrecognized addresses must never become Python references.
        ctypes.memset(ptr + offset, 1, np.dtype(object).itemsize)
        self.assertRaises(ValueError, records.item)
        self.assertGreater(sys.getsizeof(records), sys.getsizeof(records[:]))

    def test_object_buffer_lifetime(self):
        import ctypes, weakref

        class Item:
            pass

        item = Item()
        other = object()
        ref = weakref.ref(item)
        a = np.array([other, item], dtype=object)
        view = a[::-1]
        self.assertEqual(view.ctypes.data, a.ctypes.data + a.itemsize)
        del item
        self.assertIsNotNone(ref())
        ctypes.memset(view.ctypes.data, 0, a.itemsize)
        self.assertIsNone(a[1])
        self.assertIsNone(ref())
        self.assertIs(view[1], other)
        self.assertEqual(view.tobytes()[: a.itemsize], bytes(a.itemsize))
        a[1] = other
        self.assertIs(view[0], other)

    def test_block_concatenation_order(self):
        a = np.array([[1, 2], [3, 4]], order="F")
        rows = [[a, a], [a, a]]
        expected = [[1, 2, 1, 2], [3, 4, 3, 4]] * 2
        for method in (np._block_slicing, np._block_concatenate):
            out = method(rows, 2, 2)
            self.assertEqual(out.tolist(), expected)
            self.assertTrue(out.flags.f_contiguous)
        self.assertRaises(TypeError, np.stack, (x for x in rows))
        self.assertRaises(ValueError, np.block, [[a], a])
        self.assertEqual(np.concatenate(([0.0], [1]), dtype="U").tolist(), ["0.0", "1"])

    def test_concrete_descriptors(self):
        self.assertIs(type(np.dtype(">i4")), np.dtypes.Int32DType)
        self.assertEqual(np.dtypes.Float32DType(), np.dtype("f4"))
        self.assertIs(np.dtypes.Int8DType.type, np.int8)
        self.assertEqual(np.dtypes.BytesDType(4).itemsize, 4)
        values = np.array(["longer text", "δ"], dtype=np.dtypes.StringDType())
        self.assertEqual((values + "!").tolist(), ["longer text!", "δ!"])
        self.assertTrue(values.dtype.hasobject)
        self.assertEqual(np.astype(np.array([1]), np.float32).dtype, np.float32)
        self.assertEqual(np.min_scalar_type(-127), np.int8)

    def test_tolerance_comparison(self):
        self.assertTrue(np.allclose([1, np.inf], [1.000001, np.inf]))
        self.assertTrue(np.array_equal([np.nan, 2], [np.nan, 2], equal_nan=True))
        self.assertFalse(np.array_equal([1], [1, 1]))
        self.assertFalse(np.isclose(0.0, 0.1))

    def test_integer_input_and_arithmetic_are_different(self):
        for code in ("i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8"):
            info = np.iinfo(code)
            a = np.array([info.max], dtype=code)
            self.assertEqual((a + 1).item(), info.min)
            self.assertEqual(a.itemsize * 8, info.bits)
            self.assertEqual(a[0].dtype, a.dtype)
            self.assertEqual(a[0].item(), info.max)
            with self.assertRaises(OverflowError):
                np.array([info.max + 1], dtype=code)
        self.assertEqual(np.array([255]).astype("i1").item(), -1)
        self.assertEqual(np.int8(127) + 1, -128)
        self.assertTrue(np.issubdtype(np.int16, np.signedinteger))
        self.assertFalse(isinstance(np.int16(4), int))
        self.assertIsInstance(np.complex128(1j), complex)
        self.assertNotIsInstance(np.complex64(1j), complex)

    def test_representation_and_views(self):
        values = np.array([1, 256], dtype=">i2")
        self.assertEqual(values.tobytes(), b"\0\1\1\0")
        self.assertEqual(values.view("u1").tolist(), [0, 1, 1, 0])
        self.assertEqual(values[::-1].tobytes(), b"\1\0\0\1")
        self.assertEqual(np.dtype("float32").type, np.float32)
        self.assertEqual(np.float16(1 + 2**-11).item(), 1)
        self.assertEqual(np.float16(2**-24).item(), 2**-24)
        self.assertEqual(np.finfo("e").max, 65504)
        a = np.array([1 + 2j, 2 - 3j], dtype="complex64")
        a[::-1].imag[0] = 4
        a.real[0] = -1
        self.assertEqual(a.tolist(), [-1 + 2j, 2 + 4j])
        self.assertEqual(a.imag.strides, (8,))
        self.assertIs(a.imag.base, a)
        self.assertEqual(np.abs(a).dtype, np.float32)
        self.assertEqual(np.conj(a).tolist(), [-1 - 2j, 2 - 4j])

    def test_records_object_and_dates(self):
        dt = np.dtype([("key", "<u2"), ("weight", ">f4")], align=True)
        records = np.array([(1, 2.5), (2, 3.5)], dt)
        self.assertEqual(dt.itemsize, 8)
        self.assertEqual(dt.fields["weight"][1], 4)
        records[::-1]["weight"][0] = 4.5
        self.assertEqual(records.tolist(), [(1, 2.5), (2, 4.5)])
        self.assertEqual(np.array(["ab", "abc"], "U2").tolist(), ["ab", "ab"])
        token = object()
        arr = np.array([token], dtype=object)
        self.assertIs(arr.copy()[0], token)
        days = np.array(["2000-02-29", "NaT", "2000-03-02"], "M8[D]")
        self.assertEqual(str(days[0]), "2000-02-29")
        self.assertEqual(np.isnat(days).tolist(), [False, True, False])
        self.assertEqual(int(days[2] - days[0]), 2)
        self.assertEqual(str((days + np.timedelta64(1, "D"))[0]), "2000-03-01")

    def test_casting_and_weak_scalars(self):
        self.assertEqual(np.promote_types("i2", "u2"), np.int32)
        self.assertEqual(np.result_type(np.array([1], "f4"), 1.5), np.float32)
        self.assertEqual(np.result_type(np.uint64, np.int64), np.float64)
        self.assertFalse(np.can_cast("i8", "u8", "safe"))
        self.assertTrue(np.can_cast("u2", "i2", "same_kind"))
        a = np.array([1, 2], "int8")
        self.assertIs(a.astype("i1", copy=False), a)
        self.assertEqual((a + 1).dtype, np.int8)
        with self.assertRaises(OverflowError):
            np.add(a, 128)
        with self.assertRaises(TypeError):
            np.add(a, 0.5, out=a)
        with self.assertRaises(TypeError):
            a.astype("uint8", casting="safe")


class Ufuncs(unittest.TestCase):
    def test_scalar_operators(self):
        extended = np.longdouble(2)
        self.assertIs(np.result_type(extended, 1j).type, np.clongdouble)
        for result in (extended + 1j, extended / 1j, extended**1j):
            self.assertEqual(result.dtype.itemsize, 2 * extended.dtype.itemsize)
        self.assertIs(np.float16(0.1) == 0.1, np.True_)
        self.assertIs(np.complex64(2j) > 1j, np.True_)
        self.assertEqual(np.int32(2) * [1, 3], [1, 3, 1, 3])
        with self.assertRaises(TypeError):
            [1, 3] * np.float64(2)
        for cls in (np.float16, np.float32, np.float64, np.longdouble):
            q, r = divmod(cls(2), cls(-2))
            self.assertIs(type(r), cls)
            self.assertEqual(q, -1)
            self.assertTrue(np.signbit(r))
        with np.errstate(over="raise"):
            with self.assertRaises(FloatingPointError):
                -np.int8(-128)
            with self.assertRaises(FloatingPointError):
                abs(np.int16(-32768))
        with np.errstate(all="ignore"):
            result = np.complex128(complex(1, np.nan)) / np.complex128(0)
            self.assertTrue(np.isposinf(result.real))
            self.assertTrue(np.isnan(result.imag))

    def test_swapped_extended_precision_keeps_storage(self):
        from pcc_numpy._extended import decode, encode

        for number in (2.2, -1.1, 1.0, -0.0, 0.0):
            raw = encode(number, 63).to_bytes(16, "little")
            swapped = int.from_bytes(raw, "big")
            self.assertEqual(encode(decode(swapped, 63), 63), swapped)
        for bits in (
            0xFFFF << 112,
            (0x7FFF << 64) | 0x1234,
            (1 << 127) | (0x3FFF << 64) | (1 << 63),
        ):
            self.assertEqual(encode(decode(bits, 63), 63), bits)

    def test_extended_divmod_preserves_lower_bits(self):
        from pcc_numpy._extended import decode, _pack

        for precision in (63, 112):
            denominator = 1 << precision
            a = decode(_pack(denominator + 1, denominator, precision), precision)
            b = decode(_pack(1, 1, precision), precision)
            q, r = divmod(a, b)
            self.assertEqual(q, 1)
            self.assertEqual(r.as_integer_ratio(), (1, denominator))
            self.assertEqual(
                divmod(-a, b)[1].as_integer_ratio(), (denominator - 1, denominator)
            )
            self.assertEqual(divmod(1, a), (0, 1))

    def test_call_and_overlap(self):
        self.assertIsInstance(np.add, np.ufunc)
        self.assertIs(np.divide, np.true_divide)
        self.assertEqual((np.add.nin, np.add.nout, np.add.identity), (2, 1, 0))
        self.assertEqual(
            np.add.resolve_dtypes((np.dtype("i1"), int, None)), (np.int8,) * 3
        )
        a = np.arange(6, dtype="i2")
        dest = a[1:]
        result = np.multiply(
            a[:-1], 3, out=dest, where=[True, False, True, True, False]
        )
        self.assertIs(result, dest)
        self.assertEqual(a.tolist(), [0, 0, 2, 6, 9, 5])
        self.assertEqual(np.add.outer([1, 2], [10, 20]).tolist(), [[11, 21], [12, 22]])
        fraction = np.zeros(2)
        f, w = np.modf([1.5, -3.75], out=(fraction, None))
        self.assertIs(f, fraction)
        self.assertEqual((f.tolist(), w.tolist()), ([0.5, -0.75], [1.0, -3.0]))

    def test_unbuffered_at_and_custom_function(self):
        a = np.zeros(4, int)
        np.add.at(a, [0, 1, 1, -1], [2, 3, 4, 5])
        self.assertEqual(a.tolist(), [2, 7, 0, 5])
        np.negative.at(a, [1, 3])
        self.assertEqual(a.tolist(), [2, -7, 0, -5])
        b = np.zeros((2, 2), int)
        np.add.at(b, ([1, 1, 0], [0, 0, 1]), 1)
        self.assertEqual(b.tolist(), [[0, 1], [2, 0]])
        f = np.frompyfunc(lambda x, y: x + "-" + y, 2, 1)
        self.assertEqual(f(["a", "b"], "z").tolist(), ["a-z", "b-z"])

        class Foreign(np.lib.mixins.NDArrayOperatorsMixin):
            def __array_ufunc__(self, f, method, *args, **kwargs):
                return f.__name__, method

        self.assertEqual(Foreign() + 2, ("add", "__call__"))

    def test_contiguous_double_arithmetic(self):
        values = np.array([99.0, 1.0, -0.0, 2.0, -3.0, 7.0])[1:5]
        self.assertEqual((2 - values).tolist(), [1.0, 2.0, 0.0, 5.0])
        self.assertEqual((values + values).tolist(), [2.0, -0.0, 4.0, -6.0])
        self.assertTrue(np.signbit((values * 2)[1]))
        np.add(values, 2, out=values)
        self.assertEqual(values.tolist(), [3.0, 2.0, 4.0, -1.0])
        with np.errstate(all="raise"):
            self.assertEqual((np.array([2.0**-1022]) * 0.5).item(), 2.0**-1023)
            for a, b, reason in [
                (2.0**-1022, 1.0 / 3, "underflow"),
                (1e-300, 1e-300, "underflow"),
                (1e308, 2.0, "overflow"),
                (0.0, np.inf, "invalid"),
            ]:
                with self.assertRaisesRegex(FloatingPointError, reason):
                    np.multiply(np.array([a]), b)

    def test_float_error_policy(self):
        previous = np.geterr()
        with self.assertRaises(FloatingPointError):
            with np.errstate(divide="raise"):
                np.divide(1, 0)
        self.assertEqual(np.geterr(), previous)
        with np.errstate(all="ignore"):
            self.assertTrue(np.isnan(np.sqrt(-1.0)))
            self.assertEqual(np.divide(1.0, -0.0), -np.inf)
            self.assertTrue(np.signbit(np.sin(-0.0)))
            self.assertTrue(np.signbit(np.negative(0.0)))
            self.assertEqual(np.nextafter(np.float32(0), np.float32(1)), 2**-149)
            self.assertEqual(np.ldexp(0.75, 3), 6.0)

    def test_today_uses_local_date_and_now_uses_utc(self):
        import datetime
        from unittest.mock import patch

        class LocalDate(datetime.date):
            @classmethod
            def today(cls):
                return cls(2001, 1, 1)

        class Time(datetime.datetime):
            @classmethod
            def now(cls, tz=None):
                return cls(2000, 12, 31, 17, 0, tzinfo=tz)

        with (
            patch("pcc_numpy._time.pytime.date", LocalDate),
            patch("pcc_numpy._time.pytime.datetime", Time),
        ):
            self.assertEqual(str(np.datetime64("today")), "2001-01-01")
            self.assertEqual(str(np.datetime64("now")), "2000-12-31T17:00:00")

    def test_object_nan_extrema_and_extended_powers(self):
        a = np.array([[1.0, 2.0], [np.nan, 4.0], [np.nan, np.nan]], object)
        self.assertEqual(np.nanmin(a, axis=0).tolist(), [1.0, 2.0])
        self.assertEqual(np.nanmax(a, axis=0).tolist(), [1.0, 4.0])
        with self.assertWarns(RuntimeWarning):
            self.assertTrue(np.isnan(np.nanmin(a[-1])))
        for dtype in (np.longdouble, np.clongdouble):
            value = np.ones(1, dtype)
            self.assertEqual(np.float_power(value, value).dtype, value.dtype)
        with np.errstate(all="raise"):
            self.assertTrue(np.isfinite(np.log(np.finfo(np.longdouble).max)))

    def test_signed_zero_and_time_interpolation(self):
        negative_zero = np.clongdouble(complex(-0.0, -0.0))
        total = np.sum(np.array([negative_zero], "G"), initial=negative_zero)
        self.assertTrue(np.signbit(total.real))
        self.assertTrue(np.signbit(total.imag))
        times = np.array([2, 4, 6], dtype="m8[s]")
        self.assertEqual(int(np.percentile(times, 25).astype("i8")), 3)
        self.assertEqual(
            np.subtract(times, times, dtype=type(times.dtype)).dtype, times.dtype
        )
        self.assertRaises(TypeError, np.subtract, times, times, dtype=times.dtype)

    def test_exact_comparisons_and_division_status(self):
        a, b = np.array([2**60], "q"), np.array([2**60 + 1], "Q")
        self.assertTrue(np.less(a, b)[0])
        self.assertFalse(np.equal(a, b)[0])
        x = np.array([-128, 0, 127], np.int8)
        with np.errstate(over="raise"):
            self.assertRaises(FloatingPointError, np.floor_divide, x, -1)
            self.assertEqual(np.remainder(x, -1).tolist(), [0, 0, 0])
        self.assertEqual(
            np.arange(6).reshape(2, 3).flatten("f").tolist(), [0, 3, 1, 4, 2, 5]
        )

    def test_complex_branch_lips_and_log_magnitude(self):
        self.assertAlmostEqual(np.log(1 + 1e-12j).real / 5e-25, 1, places=14)
        for y in (0.0, -0.0):
            self.assertEqual(np.signbit(np.arcsin(complex(2, y)).imag), np.signbit(y))
            self.assertEqual(np.signbit(np.arctanh(complex(2, y)).imag), np.signbit(y))
        self.assertEqual(np.arcsinh(complex(1e-20, 0)).real, 1e-20)

    def test_override_methods_and_where(self):
        class Custom(np.ndarray):
            def __array_ufunc__(self, f, method, *args, **kwargs):
                return method, kwargs

        a = np.arange(3).view(Custom)
        self.assertEqual(
            np.add.reduce(a, 0, None), ("reduce", {"axis": 0, "dtype": None})
        )
        self.assertEqual(np.add.accumulate(a, axis=0), ("accumulate", {"axis": 0}))
        self.assertEqual(np.multiply.outer(a, [2]), ("outer", {}))
        method, options = np.negative(np.arange(3), where=a)
        self.assertEqual(method, "__call__")
        self.assertIs(options["where"], a)

    def test_generalized_ufunc_axes_and_signature(self):
        import inspect
        import pickle
        from pcc_numpy._gufunc import parse_signature

        self.assertEqual(
            parse_signature(2, 1, "(n?,3),(3,m?)->(n?,m?)"),
            (True, (2, 2, 2), (0, 1, 1, 2, 0, 2), (6, 0, 6), (-1, 3, -1)),
        )
        self.assertRaises(ValueError, parse_signature, 2, 1, "(n?),(n)->()")
        self.assertIs(pickle.loads(pickle.dumps(np.sin)), np.sin)
        self.assertEqual(
            inspect.signature(np.matmul).parameters["keepdims"].default, False
        )
        a = np.arange(6).reshape((2, 3))
        self.assertEqual(
            np.vecdot(a, a.T, axes=[0, -1, 0], keepdims=True).tolist(), [[9, 17, 29]]
        )
        self.assertEqual(
            np.matmul(a, a, axes=[(0, 1), (1, 0), (1, 0)]).tolist(), [[5, 14], [14, 50]]
        )
        self.assertRaises(TypeError, np.add, a, a, axis=0)
        self.assertRaises(TypeError, np.add, a, a, sig="id->d")
        self.assertEqual(
            np.add.resolve_dtypes((np.dtype("i4"), np.dtype("f4"), None)),
            (np.dtype("d"),) * 3,
        )

    def test_ufunc_object_and_reduction_edges(self):
        self.assertEqual(np.sum(np.array(["ab", "cd"], object)), "abcd")
        self.assertEqual(np.logical_and.reduce(np.array([1, "xyz"], object)), "xyz")
        self.assertEqual(np.delete(np.arange(4), (1, 3)).tolist(), [0, 2])
        self.assertEqual(float(np.arange(128, dtype="e")[::-1].sum()), 8128.0)
        with np.errstate(invalid="raise"):
            self.assertRaises(FloatingPointError, np.add.reduce, [np.inf, -np.inf])
        data = np.array([[1, 2], [3, None]], object)
        out = np.array([0, 0], object)
        self.assertRaises(
            TypeError, np.vecdot, np.array([[1, 2], [3, 4]], object), data, out
        )
        self.assertEqual(out.tolist(), [5, 0])

    def test_owned_flatten_and_strided_products(self):
        a = np.arange(24.0).reshape(4, 6)[::-1, ::-2]
        self.assertTrue(a.ravel().flags.owndata)
        v = np.array([1.0, 2.0, 3.0])
        self.assertEqual(np.dot(a, v).tolist(), [122.0, 86.0, 50.0, 14.0])
        with np.errstate(invalid="raise"):
            self.assertRaises(
                FloatingPointError, np.dot, a, np.array([np.inf, 1.0, -np.inf])
            )
        x = np.array([0, 1, "NaT", 2], dtype="m8[D]")
        self.assertEqual(np.argmin(x), 2)
        self.assertEqual(np.argmax(x), 2)
        self.assertFalse(np.array([-0.0, 0.0]).any())
        self.assertTrue(np.array([0.0, np.nan]).any())

    def test_matrix_and_vectors(self):
        m = np.arange(12).reshape(2, 2, 3)
        v = np.array([1, 2, 3])
        self.assertEqual((m @ v).tolist(), [[8, 26], [44, 62]])
        self.assertEqual(np.matvec(m, v).tolist(), (m @ v).tolist())
        self.assertEqual(np.vecdot([1j, 2], [1j, 2]), 5)
        self.assertEqual(np.vecmat([1, 2], m).tolist(), [[6, 9, 12], [24, 27, 30]])


class Reductions(unittest.TestCase):
    def test_strides_masks_and_aliases(self):
        a = np.arange(24, dtype="i2").reshape(2, 3, 4)[:, :, ::-1]
        self.assertEqual(a.sum(axis=(-1, 0)).tolist(), [60, 92, 124])
        self.assertEqual(a.sum(axis=(0, 2), keepdims=True).shape, (1, 3, 1))
        self.assertEqual(
            a.sum(axis=-1, where=[True, False, True, False], initial=2)[0].tolist(),
            [6, 14, 22],
        )
        self.assertEqual(np.prod(np.ones(3, "u1")).dtype, np.uint64)
        self.assertEqual(np.add.reduce([127, 1], dtype=np.int8), -128)
        dest = a[0, :, 0]
        self.assertIs(np.add.reduce(a, axis=(0, 2), out=dest), dest)
        self.assertEqual(dest.tolist(), [60, 92, 124])

    def test_empty_and_scalar(self):
        x = np.zeros((2, 0), int)
        self.assertEqual(x.sum(axis=1).tolist(), [0, 0])
        self.assertEqual(x.prod(axis=1).tolist(), [1, 1])
        self.assertEqual(x.all(axis=1).tolist(), [True, True])
        self.assertEqual(x.any(axis=1).tolist(), [False, False])
        self.assertEqual(x.max(axis=1, initial=-2).tolist(), [-2, -2])
        self.assertEqual(np.add.reduce(np.array(3)), 3)
        self.assertEqual(np.sum([1, 2], axis=()).tolist(), [1, 2])
        with self.assertRaises(ValueError):
            np.min(x, axis=1)
        with self.assertRaises(ValueError):
            np.max([1, 2], where=[True, False])
        with self.assertRaises(ValueError):
            np.subtract.reduce(x, axis=None)
        with self.assertRaises(ValueError):
            a = np.arange(4).reshape(2, 2)
            a.sum(axis=(0, -2))

    def test_scans_and_statistics(self):
        a = np.arange(8)
        self.assertEqual(np.add.reduceat(a, [0, 4, 2, 7]).tolist(), [6, 4, 20, 7])
        self.assertEqual(np.multiply.accumulate([2, 3, 4]).tolist(), [2, 6, 24])
        self.assertEqual(
            np.cumulative_sum([2, 3, 4], include_initial=True).tolist(), [0, 2, 5, 9]
        )
        self.assertEqual(np.average([1, 2, 3], weights=[1, 1, 2]), 2.25)
        self.assertEqual(np.nanmean([2.0, np.nan, 4.0]), 3.0)
        self.assertEqual(np.nanargmax([1.0, np.nan, 5.0]), 2)
        self.assertEqual(np.var([1, 2, 3], ddof=1), 1.0)
        self.assertEqual(np.std([1.0, 3.0]), 1.0)
        self.assertEqual(np.median([4.0, 3.0, 1.0, 5.0]), 3.5)
        self.assertEqual(np.argmin([4.0, 3.0, 1.0, 1.0]), 2)


class Products(unittest.TestCase):
    def test_two_component_transform_and_mask(self):
        points = np.arange(12.0, dtype="d").reshape(2, 6).T[::-1]
        transform = np.array([[0, -1, 2], [1, 0, 1]])
        actual = points @ transform
        expected = np.array([[11.0 - j, j - 5.0, 21.0 - 3 * j] for j in range(6)])
        self.assertEqual(actual.tolist(), expected.tolist())
        self.assertEqual((~np.isclose(actual, expected)).sum(), 0)
        expected[0, 0] = np.nan
        self.assertEqual((~np.isclose(actual, expected)).sum(), 1)
        raw = np.array([0, 255, 2, 1, 0], dtype="u1").view("?")
        self.assertEqual(raw.sum(initial=10), 13)
        self.assertEqual((~raw[1:]).tolist(), [False, False, False, True])
        self.assertEqual(np.vecdot(points, points).shape, (6,))

    def test_diagonal_and_transpose_views(self):
        base = np.arange(9).reshape(3, 3)
        flip = base[:, ::-1]
        diagonal = np.einsum("ii->i", flip)
        diagonal[:] = [30, 40, 50]
        self.assertEqual(base.tolist(), [[0, 1, 30], [3, 40, 5], [50, 7, 8]])
        transposed = np.einsum(flip, [1, 0])
        transposed[0, 2] = 70
        self.assertEqual(base[2, 2], 70)
        readonly = flip.diagonal()
        with self.assertRaises(ValueError):
            readonly[0] = 1
        base[0, 2] = 22
        self.assertEqual(readonly.tolist(), [22, 40, 50])
        self.assertEqual(flip.trace(), 112)
        self.assertEqual(base.trace(offset=-1), 10)
        self.assertEqual(base.diagonal(10).shape, (0,))

    def test_dtype_and_outputs(self):
        x = np.array([100, 100], dtype="int8")
        self.assertEqual(np.einsum("i->", x), -56)
        self.assertEqual(np.einsum("i->", x, dtype="i8"), 200)
        wide = np.empty((), dtype=float)
        self.assertIs(np.einsum("i->", x, out=wide), wide)
        self.assertEqual(wide.item(), 200)
        a = np.arange(4).reshape(2, 2)
        self.assertIs(np.dot(a, a, out=a), a)
        self.assertEqual(a.tolist(), [[2, 3], [6, 11]])
        self.assertIs(np.einsum("ij->ji", a, out=a), a)
        self.assertEqual(a.tolist(), [[2, 6], [3, 11]])
        with self.assertRaises(ValueError):
            a.dot(a, out=a.T)
        with self.assertRaises(ValueError):
            a.dot(a, out=wide)
        with self.assertRaises(TypeError):
            np.einsum("i->", x, dtype="u1")

    def test_empty_and_complex_products(self):
        x = np.array([1j, 2])
        self.assertEqual(np.vdot(x, x), 5)
        self.assertEqual(np.inner(x, x), 3)
        self.assertEqual(np.einsum("i,i", x, x), 3)
        a = np.zeros((2, 0))
        self.assertEqual(np.dot(a, a.T).tolist(), [[0.0, 0.0], [0.0, 0.0]])
        self.assertEqual(np.einsum("ij,ij->i", a, a).tolist(), [0.0, 0.0])
        self.assertEqual(np.tensordot(a, a, 2).shape, ())
        self.assertEqual(np.inner(a, a).shape, (2, 2))
        self.assertEqual(
            np.kron([1, 2], [[1, 0], [0, 1]]).tolist(), [[1, 0, 2, 0], [0, 1, 0, 2]]
        )

    def test_multi_operand_paths(self):
        a = np.arange(6).reshape(2, 3)
        b = np.arange(12).reshape(3, 4)
        c = np.arange(8).reshape(4, 2)
        args = ("ij,jk,kl->il", a, b, c)
        path, _ = np.einsum_path(*args, optimize="optimal")
        for method in (False, True, "optimal", path):
            with self.subTest(method=method):
                self.assertEqual(
                    np.einsum(*args, optimize=method).tolist(), (a @ b @ c).tolist()
                )
        self.assertEqual(
            np.linalg.multi_dot([a, b, c, a]).tolist(), (a @ b @ c @ a).tolist()
        )
        self.assertEqual(np.linalg.multi_dot([a[0], b, c, c[0]]), a[0] @ b @ c @ c[0])
        with self.assertRaises(np.linalg.LinAlgError):
            np.linalg.multi_dot([a, a[0], b])
        with self.assertRaises(ValueError):
            np.linalg.outer(a, b)

    def test_shape_checks(self):
        with self.assertRaises(ValueError):
            np.einsum("ii->i", np.ones((1, 3)))
        with self.assertRaises(ValueError):
            np.einsum("...i->i", np.ones((2, 3)))
        with self.assertRaises(ValueError):
            np.einsum("i->ii", [1])
        with self.assertRaises(ValueError):
            np.einsum([1], [-1])
        with self.assertRaises(ValueError):
            np.tensordot(np.eye(3), np.eye(3), axes=([1, 1], [1, 0]))
        with self.assertRaises(ValueError):
            np.dot([1], [1, 2])
        with self.assertRaises(ValueError):
            np.trace(np.ones((3, 4)), axis1=1, axis2=-1)

    def test_zero_stride_reduction(self):
        value = 1.0 + 8196 * 2**-52
        data = np.broadcast_to(np.array(value), 100000)
        self.assertLess(abs(np.einsum("i->", data) / data.size - value), 1.5e-15)
        nulls = np.ndarray(2, dtype=object, buffer=bytes(2 * np.dtype(object).itemsize))
        self.assertIsNone(nulls[0])
        self.assertFalse(nulls.flags.writeable)
        with self.assertRaises(TypeError):
            np.ndarray(1, dtype=object, buffer=b"x" * np.dtype(object).itemsize)

    def test_contraction_precision(self):
        # The direct float32 loop rounds before adding the next term.
        small = np.array([2**24, 1, -(2**24)], "f4")
        self.assertEqual(np.einsum("i->", small), 0)
        self.assertEqual(np.einsum("i->", small, dtype="f8"), 1)
        z = np.array([16777216j, 1j, -16777216j], "c8")
        self.assertEqual(np.dot(z, np.ones(3, dtype="c8")), 0j)
        self.assertEqual(np.einsum("i->", z), 0j)
        self.assertFalse(np.signbit(np.einsum("i->", [-0.0])))
        with self.assertRaises(TypeError):
            np.einsum("i->i", [1, 2], dtype="invalid")
