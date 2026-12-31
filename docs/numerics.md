# Numerical behavior

All numerical loops are Python source. The runtime imports no NumPy, BLAS,
LAPACK or other numerical package. The reference tests load NumPy 2.4.4
separately. The [name inventory](numpy-2.4.4/api.tsv) checks availability.
The comparisons below test specific inputs.

## Try the three layers together

```python
import pcc_numpy as np

x = np.arange(6, dtype=np.int16).reshape(2, 3)[:, ::-1]
y = np.full(x.shape, -1, dtype=np.float32)
np.add(x, 0.5, where=x > 1, out=y)
assert y.tolist() == [[2.5, -1.0, -1.0], [5.5, 4.5, 3.5]]
assert x.sum(axis=-1, where=x > 1, keepdims=True).tolist() == [[2], [12]]
assert np.multiply.accumulate(x, axis=1).tolist() == [[2, 2, 0], [5, 20, 60]]
```

## Representation and casts

[`_dtype.py`](../pcc_numpy/_dtype.py) resolves type names, Python types,
byte order, field offsets and promotion. [`dtypes.py`](../pcc_numpy/dtypes.py)
provides the concrete descriptor classes. Fixed-width values live in a
Python byte buffer. Object and variable-length string slots hold Python
references. Slices, complex components and record fields keep the original
allocation alive. Public strides use bytes.

An integer supplied by Python must fit the requested width. A fixed-width
arithmetic result wraps at that width. A Python scalar in an array operation
can take its precision from the array. For example, adding 1 to an int8 array
keeps int8. Adding an int64 array can change the result to int64.

Tests cover bool, signed and unsigned 8/16/32/64-bit integers, binary16/32/64,
complex64 and complex128. The long-double names currently use binary64
components, as on macOS arm64. Extended precision on other machines is open.
String, datetime, timedelta, object and structured dtypes have narrower
coverage. Nested object fields, full calendar and missing-value behavior,
and the complete set of casting and layout options still need work.

## Universal functions

[`_ops.py`](../pcc_numpy/_ops.py) registers 90 operations and 16 aliases.
[`_ufunc.py`](../pcc_numpy/_ufunc.py) selects a loop and walks the inputs
using broadcast strides. An output can overlap an input or the mask.
The elementwise loop stages results before writing through the output view.
Masked-off positions retain the existing output. A fresh output starts
zeroed. The `at` method applies updates in order so a repeated index sees
earlier writes. [`lib/mixins.py`](../pcc_numpy/lib/mixins.py) comes from
NumPy with its operation import redirected to these Python ufuncs.

[`_loops.py`](../pcc_numpy/_loops.py) implements arithmetic, comparisons,
logical operations and bit operations. [`_elementary.py`](../pcc_numpy/_elementary.py)
implements elementary functions using range reduction and Python arithmetic.
The test tolerances in [compare_numeric.py](../tests/compare_numeric.py)
are tied to the output dtype. They do not establish correct rounding for
every input. Further checks include complex branch cuts, floating-point
warning flags, generalized ufunc axis options, custom dtype loops, and
mixed advanced indices in `at`.

## Reductions

[`_reductions.py`](../pcc_numpy/_reductions.py) separates axes that identify
the output from axes that feed one accumulator. Each iterator reads actual
strides. This works on reversed arrays and on non-adjacent axes. A masked
reduction skips unselected elements. Reductions without an identity require
an initial value when masked.

Integer sum and product widen the accumulator by default. Floating addition
uses a balanced tree for contiguous blocks. Other loops preserve iteration
order. A reduction can keep its axes, write to an existing view or return
a scalar. The same machinery supports scans and segmented reductions.
The reference cases cover common reductions, statistics, NaN variants,
`accumulate`, `reduceat` and empty inputs. Further work includes memory use
for large statistical reductions, all accumulator/output casting combinations
and agreement on ill-conditioned inputs.

## Verification

Run the focused tests from the checkout.

```sh
python -S -m unittest tests.test_numeric
uv run --no-project --python 3.14 --with numpy==2.4.4 python -m unittest tests.compare_numeric
```

The deterministic comparison grid checks all 14 numeric types pairwise for
promotion and casting, 90 operations across 14 input choices, 42 binary
operations across 196 type pairs and 33 reduction functions across three
axis choices and 14 dtypes. Some inputs deliberately exercise exceptions.
The grids overlap. The tests also check bytes, masks, empty arrays, negative
strides, output aliasing and selected numerical edge cases.

## PCC compiler dependency

The native macOS arm64 compiler from `python-cc` 0.1.8, revision
`c4180be87`, stops while compiling the package. Like NumPy, the Python
`complex128` scalar inherits from the built-in `complex` type. This triggers
`PCC-PY-BUILTIN-BASE-UNIMPLEMENTED`. The previous example run predates
the new scalar hierarchy. It cannot qualify the current source.

The compiler needs to support the base class, construction and value access.
After that change, compare the current example with the Python result.

```sh
mkdir -p build
python -S example.py > build/reference.txt
pcc1 --backend self example.py -o build/numeric-example
./build/numeric-example > build/native.txt
diff -u build/reference.txt build/native.txt
```
