# NumPy 2.4.4 submodules

The [API inventory](numpy-2.4.4/api.tsv) checks 1,692 module and class
members in addition to the 497 top-level names on macOS arm64. All resolve
with the reference category. The same function can have multiple import
paths. For example, `ma.masked_where` and `ma.core.masked_where` count twice.

The baseline is NumPy 2.4.4's public module list on Python 3.15.3.
[The generator](../tools/numpy_inventory.py) checks each module's
`__all__` or its public attributes, plus selected classes. It also checks
`lib.format` via public attributes and the optional `typing.mypy_plugin.plugin`
entry point because their export lists are empty. For the deprecated
`matlib` module it checks eight matrix-specific functions without recounting
the full top-level namespace. The list excludes private modules, build
tools such as the historical `distutils` tree, and the native C API.
Membership alone cannot establish compatible results, errors or performance.

## A few checks to try

Run this from the checkout with Python 3.15.3 and no site packages.

```python
import pcc_numpy as np

a = np.ma.array([2., 100., 6.], mask=[False, True, False])
assert a.mean() == 4.
assert (a + 1).tolist() == [3., None, 7.]

signal = np.arange(29, dtype=float)
spectrum = np.fft.rfft(signal)
np.testing.assert_allclose(np.fft.irfft(spectrum, n=29), signal, atol=1e-11)

matrix = np.array([[3., 1.], [1., 2.]])
rhs = np.array([9., 8.])
solution = np.linalg.solve(matrix, rhs)
np.testing.assert_allclose(matrix @ solution, rhs)
```

## Implementation and evidence

- [FFT](../pcc_numpy/fft/__init__.py) reuses NumPy's axis and shape handling.
  The Python transform splits composite lengths by radix and uses chirp
  convolution for large primes. Tests cover real and complex transforms,
  normalization, odd lengths, reversed axes and output arrays.
- [Linear algebra](../pcc_numpy/linalg/_decomp.py) uses pivoted elimination,
  Householder QR, Jacobi rotations and shifted QR. Tests check reconstruction,
  orthogonality, eigenpair residuals, least squares, batched inputs and
  singular errors. Ill-conditioned problems, repeated eigenvalues and
  convergence on large inputs need more testing.
- [Polynomial families](../pcc_numpy/polynomial) use the upstream Python
  modules with local imports. The suite covers six bases, domain conversion,
  evaluation, calculus, fitting, roots, Vandermonde arrays and quadrature.
- [Masked arrays](../pcc_numpy/ma/core.py) and
  [records](../pcc_numpy/lib/recfunctions.py) use paired data and mask
  views. Tests check mask propagation, hard masks, field writes, joins,
  conversions, missing text values and memory maps. Nested object fields,
  duplicated join keys and combinations of subclass and view semantics
  still need work. Stride tricks reject views outside the storage or off
  the current element grid.
- [Random sampling](../pcc_numpy/random.py) and
  [distributions](../pcc_numpy/_distributions.py) run in Python. Tests compare
  raw words, stream jumps, saved state, legacy and modern draws, probability
  constraints and selected seeded distributions. Algorithms and rounding can
  differ for other distributions and draw orders. Numerical tables in
  [the sampler](../pcc_numpy/_sampling.py) are verified during inventory
  generation against NumPy 2.4.4.
- [Testing](../pcc_numpy/testing) includes assertion, warning, threading,
  temporary file and override utilities. The optional mypy hook resolves
  platform scalar widths when loaded by mypy. Python `ctypes` handles
  caller-requested library loading, pointers and bit-generator callbacks.
  The ctypes adapters reuse NumPy's Python pointer cache and dtype conversion
  logic. Array flags, shape and dtype are checked before passing a pointer.
  A pointer alone does not keep its allocation alive. Retain the owner for
  as long as a consumer can use the pointer.
  The `cffi` view requires the caller to have imported CFFI. Numerical
  kernels use no external computation library. The package does not ship
  a Fortran compiler or a NumPy C extension ABI.

## Reproduce

Set up the [Python 3.15.3 reference environment](migration.md#reference-environment)
before running the second command.

```sh
uv run --no-project --python 3.15.3 python -S -m unittest tests.test_submodules
build/ref-python3153/bin/python -m unittest tests.compare_submodules
```

The [standalone checks](../tests/test_submodules.py) run without NumPy.
The [reference checks](../tests/compare_submodules.py) load both packages
and compare names, categories, shapes, dtypes, values and mutation effects.
See [the migration guide](migration.md#reproduce-the-inventory) to regenerate
the source and interface reports.
