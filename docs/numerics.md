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
complex64 and complex128. Long double uses binary64 components on macOS
arm64. On Linux x86-64 each component occupies 16 bytes with an 80-bit x87
value and six padding bytes. The Linux arm64 layout uses IEEE binary128.
The [extended formats](../pcc_numpy/_extended.py) use integer ratios and
round-to-nearest-even for finite arithmetic in addition, subtraction,
multiplication and division. Other operations, including transcendental
functions and display, may still round through Python's binary64 float.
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
warning flags, generalized ufunc axis options and custom dtype loops.

## Indexing and masks

An integer array selects a copy. Assigning through the same index expression
updates the original storage. Multiple integer arrays broadcast together.
Adjacent index arrays insert their dimensions at the first indexed axis.
A slice, a new axis or an ellipsis between two groups moves those dimensions
to the front. Boolean arrays consume their own rank in source axes.

```python
import pcc_numpy as np

a = np.arange(12).reshape(3, 4)
assert a[[2, 0], [1, 3]].tolist() == [9, 3]
assert a[np.ix_([2, 0], [1, 3])].tolist() == [[9, 11], [1, 3]]
assert np.shares_memory(a, a[:, 1:3])
assert not np.shares_memory(a, a[:, [1, 2]])
a[a % 2 == 0] = -1
assert a[0].tolist() == [-1, 1, -1, 3]

counts = np.zeros(3, int)
counts[[1, 1]] += 1
assert counts[1] == 1
np.add.at(counts, [1, 1], 1)
assert counts[1] == 3
```

The [index planner](../pcc_numpy/_advanced.py) snapshots the index offsets
before a write. Basic slice axes use the original strides. `ufunc.at` reads
the updated value at each occurrence of an index. The [selection
helpers](../pcc_numpy/_selection.py) distinguish three ways to write a mask.
`copyto` broadcasts the source and mask. `putmask` cycles values by flat
destination position. `place` advances only for true positions.

Use `take_along_axis` with indirect sorting results. For flat coordinates,
`ravel_multi_index` and `unravel_index` support C and Fortran index order.
`packbits` and `unpackbits` support both bit orders. The [comparison
tests](../tests/compare_indexing.py) exercise 665 mixed triples of indices,
including empty selections, and check additional strided reads and writes.

## Sorting and selection

The [ordering code](../pcc_numpy/_sorting.py) applies a Python implementation
of each sort to one axis at a time. Stable sorting merges equal values in input
order. Quicksort uses a depth limit with a heap fallback. Partitioning skips
subranges that contain no requested rank. Numeric order puts real NaNs and
`NaT` last. Complex comparisons distinguish which components are NaN.

```python
import pcc_numpy as np

a = np.array([[8, 2, 2], [1, 5, 3]])
order = np.argsort(a, axis=1, stable=True)
assert order.tolist() == [[1, 2, 0], [0, 2, 1]]
assert np.take_along_axis(a, order, axis=1).tolist() == [[2, 2, 8], [1, 3, 5]]
assert np.partition(a, 1)[:, 1].tolist() == [2, 3]
values, inverse = np.unique(a, return_inverse=True)
assert values[inverse].tolist() == a.tolist()
```

The [ordering comparisons](../tests/compare_sorting.py) check values and
stable permutations, then verify rank values, both partition inequalities
and the permutation of source positions. Equal keys in unstable sorts, values
within partitions and unique values requested without sorting can appear in a
different order from a particular NumPy build. Object comparisons, custom
array subclasses, overlapping record fields and matrix-class directives in
`r_` and `c_` have narrower coverage. The mask operations use ordinary
arrays. [MaskedArray](submodules.md) stores an independent mask and propagates
it through slicing, arithmetic and reductions.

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

## Tensor products and contractions

A single input to `einsum` can give a writable view. The diagonal stride is
the sum of the original strides. The separate `diagonal` function returns a
read-only view of the same storage.

```python
import pcc_numpy as np

a = np.arange(9).reshape(3, 3)
np.einsum("ii->i", a)[:] = 0
assert a.trace() == 0
assert np.einsum("ij,j->i", a, [1, 2, 3]).tolist() == [8, 18, 20]
z = np.array([1j, 2])
assert np.inner(z, z) == 3
assert np.vdot(z, z) == 5
```

The [direct loop](../pcc_numpy/_products.py) walks output labels and sums
the remaining labels. It accepts string or integer subscripts, ellipses,
broadcasting, a requested dtype and an output array. It stages values before
writing through an overlapping output. `dot` requires a C-contiguous output
with exactly the result dtype. A full `tensordot` contraction keeps a
zero-dimensional array.

With `optimize=True`, `"optimal"` or an explicit path from `einsum_path`,
the [planner](../pcc_numpy/_core/einsumfunc.py) selects operands and groups
axes. Each pair uses the existing Python broadcast or matrix loop. The
[matrix chain planner](../pcc_numpy/linalg/__init__.py) chooses a split for
each subchain using integer multiplication counts.

The two routes can round differently. The direct loop groups contiguous
real sums in 16-byte groups and rounds float32 intermediates to their
declared width. Different CPU reduction orders, fused operations and
exceptional values can still differ from the reference. The comparison
grid covers 196 numeric dtype pairs for each of four products and 19
expressions in three planning modes. It also checks strides, overlapping
outputs and error types on selected inputs.

## Verification

Run the focused tests from the checkout.

Set up the [Python 3.15.3 reference environment](migration.md#reference-environment)
before running the second command.

```sh
uv run --no-project --python 3.15.3 python -S -m unittest tests.test_numeric
build/ref-python3153/bin/python -m unittest tests.compare_numeric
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

PCC [6ba3105e7e](https://github.com/allstoalls/pcc/commit/6ba3105e7eb7a095effb42f8b7d91ab2a487f463)
adds the base class, construction and value access. The native regression
and an end-to-end run of this package remain pending in
[PCC issue 405](https://github.com/allstoalls/pcc/issues/405).
Use a matching compiler and runtime archive for the next check.

```sh
mkdir -p build
uv run --no-project --python 3.15.3 python -S example.py > build/reference.txt
pcc1 --backend self example.py -o build/numeric-example
./build/numeric-example > build/native.txt
diff -u build/reference.txt build/native.txt
```
