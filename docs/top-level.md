# Top-level coverage for NumPy 2.4.4

The [inventory](numpy-2.4.4/api.tsv) records every entry in NumPy 2.4.4's
`__all__` on macOS arm64. All 497 names resolve with the expected category in
`pcc_numpy`. They comprise 284 callables, 106 ufunc names, 71 classes,
19 values and 17 namespaces. Aliases count separately. The package reports its own release
in `__version__`. The source inventory uses NumPy only as a reference.

Linux x86-64 has two additional aliases, `float128` and `complex256`, giving
499 names. They refer to `longdouble` and `clongdouble`. The size in an alias
includes any padding. The [layout notes](numerics.md#representation-and-casts)
describe the precision of each component.

## Try a round trip

This example reads text, computes quantiles and persists an array in Fortran
order. It runs with only the checkout and the Python standard library.

```python
import io
import pcc_numpy as np

a = np.loadtxt(io.StringIO("1,3\n5,7\n9,11\n"), delimiter=",")
q = np.quantile(a, [0.25, 0.75], axis=0)
assert q.tolist() == [[3.0, 5.0], [7.0, 9.0]]

buf = io.BytesIO()
np.savez_compressed(buf, data=np.asfortranarray(a), quartiles=q)
buf.seek(0)
with np.load(buf) as saved:
    assert saved["data"].flags.f_contiguous
    np.testing.assert_array_equal(saved["quartiles"], q)
```

## What the checks establish

[Standalone regressions](../tests/test_top_level.py) check layout, writeback,
buffer ownership, configuration and errors with site packages disabled.
[Reference comparisons](../tests/compare_top_level.py) exercise the same
operations alongside NumPy 2.4.4. They compare dtypes and shapes as well as
results. Examples include the following.

| Area | Checked behavior | Limits |
| --- | --- | --- |
| [Construction](../pcc_numpy/_construction.py) and [iteration](../pcc_numpy/_iteration.py) | C and Fortran strides, subarray iterators, insertion, nested iteration, broadcasting, writable output views | Custom subclasses, dispatch, iterator buffering and combinations of casting flags need further coverage. |
| [Numerical functions](../pcc_numpy/_functions.py) and [padding](../pcc_numpy/_padding.py) | Nonuniform gradients, periodic interpolation, complex correlation, convolution, windows, boundary modes | Arithmetic uses Python loops. Bitwise agreement on all machines and extended precision remain open. |
| [Statistics](../pcc_numpy/_statistics.py) | Thirteen quantile methods, selected weighted reductions, eight histogram estimators, multidimensional bins and covariance | Empty slices, missing data, all warning paths and in-place selection need further tests. |
| [Polynomials](../pcc_numpy/_polynomials.py) | Coefficient arithmetic, roots, evaluation, real, complex and multi-column fits | Iterative root finding and the Jacobi least-squares solver can differ on multiple roots and ill-conditioned inputs. |
| [Time](../pcc_numpy/_calendar.py) and [record fields](../pcc_numpy/_classes.py) | Holidays, offsets, reversed business-day counts and field writeback | Time zones, extreme dates, nested fields and matrix subclasses have partial coverage. |
| [Binary](../pcc_numpy/_io.py) and [text](../pcc_numpy/_text.py) files | Both directions for numeric NPY and NPZ files, byte order, memory maps, text columns and missing values | Object pickles are implementation-dependent. Loading pickles requires explicit opt-in and trusted input. Full masked-array semantics remain open. |
| [Printing](../pcc_numpy/_printing.py) | Precision, layout, scoped settings and short round-trip decimals for 16-, 32- and 64-bit floats | Legacy modes, line wrapping and scalar formatting have partial coverage. |
| [Random sampling](../pcc_numpy/random.py) | Five bit generators, seeded standard normals and exponentials, uniform and integer draws | Other distributions can use different sampling algorithms. Exact sequences depend on the distribution and draw order. |

## Package boundaries

- `char`, `strings`, `emath`, `core`, `random`, `testing`, `ctypeslib` and
  `f2py` provide subsets of their respective modules. Namespace members are
  tracked separately in the inventory. `np.test()` runs the installed smoke
  tests. Run the repository tests for broader coverage.
- CPU DLPack imports and exports use standard-library `ctypes` to describe
  legacy and version 1.0 CPython capsules. The recipient retains the
  allocation until its last view is released. Versioned imports preserve
  the read-only flag. Legacy imports are read-only. File-backed arrays
  use `mmap`. Numerical loops run in Python.
- `f2py.run_main` can read simple Fortran subroutine declarations and emit a
  signature with `-h`. It does not compile Fortran extensions. The include
  directories document the current boundary. No NumPy C API headers or
  compatible slots are shipped.
- The top-level count gives no performance or native compiler guarantee.
  See the [submodule guide](submodules.md) for transform, solver and
  random stream tests. The [migration guide](migration.md) tracks ABI work.
