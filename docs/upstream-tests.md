# Running the NumPy 2.4.4 tests

The [test inventory](numpy-2.4.4/tests.tsv) tracks 195 Python test files in the
NumPy source archive. The mirror in [tests/upstream](../tests/upstream)
contains 144 test files with 6,718 test definitions, plus 47 helpers and data
files. Parametrization changes the number of cases that pytest runs.

## What runs

Each group runs whole files. The [group list](../tools/numpy_upstream.py)
and the `group` column in the inventory identify the 84 files enabled in CI.
Run one group at a time in a fresh interpreter. The runner requires an
environment without NumPy and disables automatic pytest plugin loading.
Python 3.14 provides the Python-level buffer protocol used by the Unicode tests.
CI sets `NPY_AVAILABLE_MEM=2GiB` for NumPy’s memory guard. Four string cases
that request about 4.3 GB each require a larger test environment. The format
tests read historical NumPy object arrays from the verified archive. Object
loading requires explicit pickle permission. Only enable it for trusted data.

```sh
for group in transforms arrays numeric scalars storage strings
do
    uv run --no-project --isolated --python 3.14 --with pytest==9.2.0 --with hypothesis==6.179.0 python tools/numpy_upstream.py "$group" || exit 1
done
python -S -m unittest tests.test_reference_vectors tests.test_inventory
```

| Group | Files | Coverage |
| --- | ---: | --- |
| transforms | 19 | Polynomial families, legacy polynomials, FFT, seed sequences and array helpers |
| arrays | 18 | Indexing, padding, bit packing, scalar methods, matrix views and error handling |
| numeric | 14 | Limits, binary16 conversions and rounding, scalar inheritance, Unicode, set operations, histograms and matrix interactions |
| strings | 3 | Fixed-width strings, chararray and variable-length UTF-8 storage |
| storage | 14 | DLPack, loadtxt, NPY and NPZ, memory maps, formatting, masked subclasses, casts, NaN statistics and index grids |
| scalars | 15 | NEP 50 promotions, constructors, array protocols, typing, records, masks, shared memory and einsum |

Each test retains its assertions, tolerance, parameters and pytest marks.
The generator redirects imports and qualified package names in checks of
`__module__` and in pytest warning filters. For embedded protocol 0 dtype
pickles the leading GLOBAL import changes from `numpy.dtype` to
`pcc_numpy.dtype`. The serialized state and all other literals stay unchanged.
The runner reports skips, expected failures and unexpected passes separately.
The [independent vector checks](../tests/test_reference_vectors.py) read
20 floating-point datasets. They compare IEEE encodings against the error
budget in each row, including exceptional values. The 10 generator datasets
compare each raw word exactly. These checks run on CPython 3.11 and 3.14.
Comparisons with an installed NumPy wheel run in a separate step.

## Scope of the mirror

- `pending` marks the other 60 mirrored test modules. Their behavior remains
  unverified. The `native_imports` column flags 31 of these files with
  explicit imports of native NumPy modules such as `_multiarray_tests`.
  This includes function-local imports. Dynamic imports and indirect
  dependencies can impose additional requirements.
  Others include large allocations or numerical paths still to be qualified,
  such as linear algebra, random distributions and file I/O.
  For example, the shape tests build a tuple of over two billion references.
  Check a file's prerequisites and memory use before running it.
- `fixture` covers helpers and data. The archive's non-Python fixtures are
  copied byte for byte. Binary pickle fixtures are data for the upstream
  tests and are never executed by the inventory tool.
- `excluded` covers 51 files for build tooling, package stubs, static
  type checking and vendored C API compatibility tests. Runtime typing tests
  are included in the scalars group.

[Regenerate the inventory](migration.md#reproduce-the-inventory) with
`--copy-tests` to reproduce the mirror. The generator verifies the source
archive and uses AST byte offsets to relocate Python imports. The
`case_` filename prefix keeps the mirrored files separate from the local
unittest suite. The inventory records SHA-256 digests of source and destination.
The default inventory check detects local edits to the mirrored files.

NumPy's [license](../licenses/NUMPY.txt), [masked array notice](../licenses/NUMPY-MA.txt)
and [random algorithm notices](../licenses/NUMPY-RANDOM.txt) accompany the sources.
