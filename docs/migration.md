# Porting NumPy to Python

The baseline is the [NumPy 2.4.4 source distribution](https://pypi.org/project/numpy/2.4.4/#files).
Use [the checklist](numpy-2.4.4/README.md) to find a source file, then pick a
small observable behavior. The reference package stays in the test environment.
All shipped implementations run as Python source.

## How to read the reports

- [files.tsv](numpy-2.4.4/files.tsv) assigns every regular file in the
  `numpy/` subtree one action. Paths are relative to that directory.
  [outside.tsv](numpy-2.4.4/outside.tsv) counts the rest of the distribution
  by directory, including documentation, benchmarks and vendored build tools.
- [reuse.tsv](numpy-2.4.4/reuse.tsv) pairs upstream and local definitions.
  A star denotes a whole module. `copied` files match the release bytes.
  `relocated` files match after the listed module-name substitutions in the
  generator. For individual definitions, `same-body` compares syntax trees
  without docstrings and the outer decorators. `adapted` records other changes.
  The comparison covers the definition, not the behavior of the objects it calls.
- [python.tsv](numpy-2.4.4/python.tsv) includes static internal imports, even
  conditional ones, and top-level functions and classes still to review.
  A `selected` file is partially reused. A `python-port` file still has
  dependencies or namespace work. Reexports and assignments can require
  work even when there are no remaining definitions. Import edges do not
  capture dynamic dispatch, dtype protocols or every method call.
- [tests.tsv](numpy-2.4.4/tests.tsv) records every upstream test module,
  transferred fixture and both checksums. The [test guide](upstream-tests.md)
  explains how to reproduce each group and identify pending modules.
- [api.tsv](numpy-2.4.4/api.tsv) compares NumPy's top-level `__all__`,
  exported namespaces and selected submodules and classes. The exact scopes
  are in `public_rows`. For objects without `__all__` we use public names
  from `dir`. The explicit exceptions for `lib.format`, `matlib` and
  `typing.mypy_plugin` are documented in the [submodule guide](submodules.md).
  Aliases count in each scope. A dash in the last column means
  no Python function location was identified. Compare the two kind columns.
  For example, `add` is a ufunc in both packages. Test its loops separately.
- [c-api.tsv](numpy-2.4.4/c-api.tsv) combines the named slots in
  `_core/code_generators/numpy_api.py` with the separate DType table in
  `_core/include/numpy/_public_dtype_api_table.h`. Reserved slots remain
  gaps. Macros, struct layouts, ownership rules and calling conventions
  need separate checks.

The file actions distinguish runtime work from reference material.
`rewrite` includes native implementation units, Cython, generated-source
templates and the header-only PocketFFT implementation. The checklist groups
these by directory and filename. Several files can contribute to one feature.
`internal-header` and `abi-contract` files also contain inline behavior and
must be read alongside the corresponding implementations.
`optimization-reference` covers architecture-specific kernels and their
support trees. Use these for behavior and measurement targets. Implement the
numeric loops in Python. Keep `type-contract`, `reference-test`, `tooling`,
`documentation`, `notice` and `support` files separate from the runtime port.

## Next work items

1. **Qualify the native scalar hierarchy.** Check the
   [complex subclass change](numerics.md#pcc-compiler-dependency) and repeat
   the example on a compiler with the required runtime support.
2. **Extend numerical checks.** The [numerical guide](numerics.md) covers
   dtype resolution, ufuncs and reductions. Check mixed precision, structured
   fields and exceptional inputs as more Python modules begin using them.
   The [top-level coverage guide](top-level.md) lists the tests and the
   remaining limits of the 497 exports on macOS arm64 and the two extra
   Linux x86-64 aliases.
3. **Verify an extension boundary.** Start with a consumer that reads strides
   and writes through a view. Keep the base alive until the last consumer
   releases it. This requires PCC support for the binary interface.
4. **Measure kernels after validating values.** Track numerical error and
   timings for the same layouts, sizes, CPU and thread count. Keep compiler
   revision, backend and code generation flags with the measurements.

## What changed in the adapted code

The selected routines use local constructors and Python-backed strided views.
They omit NumPy's dispatch decorators. The array implementation uses
C and Fortran layouts and local ufunc dispatch. Functions that originally relied
on native operations now use local primitives. For example, stacking calls
[`concatenate`](../pcc_numpy/_join.py), `array_split` accumulates lengths in
Python and `eye` writes diagonal positions through ordinary indexing.
The tensor product code reuses the NumPy 2.4.4 axis grouping and contraction
planner. Matrix products, broadcasts and reductions run through the local
Python loops. The inventory records the corresponding definitions in
`_core/einsumfunc.py`, `_core/numeric.py`, `lib/_shape_base_impl.py` and
`linalg/_linalg.py`.

The [index and mask implementation](numerics.md#indexing-and-masks) uses
local strided storage with adapted grid, axis, triangle and mask helpers.
The [sorting implementation](numerics.md#sorting-and-selection) supplies the
permutations used by the set operations from `lib/_arraysetops_impl.py`.

The remaining top-level exports include window functions, padding, histogram
estimators and polynomial operations from NumPy's Python sources. The
[reuse record](numpy-2.4.4/reuse.tsv) includes internal helpers and class
definitions, so its counts differ from the public API counts. Random sampling
uses Python implementations of SeedSequence and five bit generators.
The tool verifies the MT19937 jump coefficients and Ziggurat lookup tables
against numerical data in the source archive. The
[random notices](../licenses/NUMPY-RANDOM.txt) accompany both distributions.

The [submodule guide](submodules.md) covers FFTs, dense factorizations,
masked arrays, structured fields, typing and the polynomial families. Module
coverage and the Python source checklist use different units. An upstream
file may contain private helpers or code already covered by a different
local implementation.

For another transfer, preserve its upstream notices and record it in
`COPIES`, `RELOCATIONS` or `SELECTION`. Add a test using only Python, then
compare a small case with NumPy. Check whether mutating the result must
affect the input. Regenerate the reports after changing source positions.

## Reference environment

Use CPython 3.15.3 even when a prebuilt NumPy wheel is unavailable. The
following commands use the verified PyPI archive to build the reference in
its own virtual environment. Only the reference uses external BLAS. The
macOS build uses Apple Clang and pkg-config to locate the OpenBLAS library.

```sh
set -e
mkdir -p build/sources
archive=build/sources/numpy-2.4.4.tar.gz
curl -fL https://files.pythonhosted.org/packages/d7/9f/b8cef5bffa569759033adda9481211426f12f53299629b410340795c2514/numpy-2.4.4.tar.gz -o "$archive"
echo "2d390634c5182175533585cc89f3608a4682ccb173cc9bb940b2881c8d6f8fa0  $archive" | shasum -a 256 -c -
ref="$PWD/build/ref-python3153"
uv venv --no-project --python 3.15.3 "$ref"
(
    if [ "$(uname -s)" = Darwin ]; then
        uv pip install --python "$ref/bin/python" scipy-openblas32==0.3.34.481.8
        "$ref/bin/python" -I -c 'import scipy_openblas32 as lib; print(lib.get_pkg_config())' > "$ref/scipy-openblas.pc"
        export PKG_CONFIG_PATH="$ref"
        export CC=/usr/bin/clang CXX=/usr/bin/clang++
        export LDFLAGS="-Wl,-rpath,$(pkg-config --variable=libdir scipy-openblas)"
    fi
    uv pip install --no-cache --python "$ref/bin/python" --config-setting=compile-args=-j4 "$archive"
)
"$ref/bin/python" -I -c 'import sys, numpy; print(sys.executable, sys.version, numpy.__file__); assert sys.version_info[:3] == (3, 15, 3) and numpy.__version__ == "2.4.4"'
```

## Reproduce the inventory

Use the [reference environment](#reference-environment) above.
The checked-in API inventory uses CPython 3.15.3 and an independent build of NumPy 2.4.4
on macOS arm64. Exported types and platform-specific names can vary with the
reference environment. The source inventory uses the same archive on all hosts.
The tool verifies the SHA-256 of the entire archive before reading entries.
It reads the source as data. It never executes code from the archive.

```sh
build/ref-python3153/bin/python tools/numpy_inventory.py build/sources/numpy-2.4.4.tar.gz --check
```

Omit `--check` to refresh the reports. Both modes verify all mirrored tests
and data. Use `--copy-tests` to regenerate the mirror and reports from the
verified archive. This replaces the files listed in the test inventory.
It leaves local implementations and the NumPy sources untouched.
