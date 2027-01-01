"""Mirror the Python runtime tests from the verified NumPy source distribution.

Keep tests importable alongside the reference package. Relocate imports and
module or source-file identities. Preserve numeric literals, expected failures,
fixtures and assertions. The case_ prefix keeps pytest selection explicit.
"""

import ast
import csv
import hashlib
import io
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "tests" / "upstream"

# Each group runs entire release test files. Never suppress a failing node.
GROUPS = {
    "display": ["_core/arrayprint"],
    "masked": ["ma/core"],
    "iterators": ["_core/nditer"],
    "io": ["lib/io"],
    "threads": ["_core/multithreading"],
    "vectors": ["_core/simd", "_core/simd_module"],
    "overlap": ["_core/mem_overlap"],
    "ufunc": ["_core/ufunc"],
    "umath": ["_core/umath"],
    "multiarray": ["_core/multiarray"],
    "generator": ["random/generator_mt19937"],
    "regression": ["_core/regression", "_core/scalarbuffer"],
    "commands": ["package/configtool", "package/scripts"],
    "platform": """
        _core/cpu_dispatcher _core/cpu_features package/numpy_config
        _core/array_interface _core/mem_policy _core/cython _core/limited_api
        random/extending package/reloading
    """.split(),
    "scalarmath": ["_core/scalarmath"],
    "statistics": ["lib/function_base"],
    "operations": ["_core/numeric", "matrixlib/matrix_linalg"],
    "descriptors": ["_core/dtype", "_core/custom_dtypes", "_core/deprecations"],
    "linalg": ["linalg/linalg", "linalg/regression"],
    "randomstate": ["random/random", "random/randomstate"],
    "assertions": ["testing/utils"],
    "transforms": """
        polynomial/chebyshev polynomial/classes polynomial/hermite
        polynomial/hermite_e polynomial/laguerre polynomial/legendre
        polynomial/polynomial polynomial/polyutils polynomial/printing
        polynomial/symbol fft/helper fft/pocketfft lib/_version lib/array_utils
        lib/ufunclike lib/polynomial _core/array_api_info random/seed_sequence
        package/matlib
    """.split(),
    "arrays": """
        lib/_iotools lib/arraypad lib/arrayterator lib/mixins lib/packbits
        lib/shape_base lib/twodim_base lib/type_check lib/utils _core/_exceptions
        _core/errstate _core/indexerrors _core/item_selection _core/scalar_methods
        ma/arrayobject matrixlib/numeric matrixlib/multiarray linalg/deprecations
    """.split(),
    "numeric": """
        _core/abc _core/datetime _core/arrayobject _core/finfo _core/function_base _core/getlimits _core/half
        _core/scalarinherit _core/unicode lib/arraysetops lib/histograms
        matrixlib/interaction matrixlib/regression ma/deprecations
        package/numpy_version
    """.split(),
    "strings": "_core/strings _core/defchararray _core/stringdtype".split(),
    "storage": """
        _core/print _core/longdouble _core/memmap _core/scalarprint _core/dlpack
        lib/_datasource matrixlib/defmatrix matrixlib/masked_matrix ma/subclassing
        _core/casting_floatingpoint_errors lib/nanfunctions lib/index_tricks lib/format lib/loadtxt
    """.split(),
    "precision": """
        _core/umath_accuracy _core/umath_complex _core/indexing _core/hashtable
        _core/numerictypes lib/stride_tricks package/warnings
    """.split(),
    "sampling": """
        random/direct random/regression random/randomstate_regression
        random/generator_mt19937_regressions random/smoke
    """.split(),
    "casting": """
        _core/api _core/argparse _core/arraymethod _core/casting_unittests _core/array_coercion package/lazyloading
        _core/conversion_utils _core/extint128
    """.split(),
    "scalars": """
        _core/nep50_promotions _core/protocols _core/scalar_ctors ma/regression
        package/_all__ lib/regression typing/runtime
        _core/records lib/recfunctions ma/mrecords ma/old_ma ma/extras _core/einsum _core/overrides _core/multiprocessing
    """.split(),
}


def selected_tests():
    for group, names in GROUPS.items():
        for name in names:
            area, stem = name.split("/")
            yield DEST / area / f"case_{stem}.py", group


# Paths moved in the Python implementation. These are module substitutions,
# never per-test rewrites.
MODULES = {
    "numpy.random._common": "pcc_numpy._random_interface",
    "numpy._core.tests._locales": "tests.upstream._core._locales",
    "numpy._core.tests._natype": "tests.upstream._core._natype",
    "numpy._core.tests.test_stringdtype": "tests.upstream._core.case_stringdtype",
    "numpy.lib.tests.test_io": "tests.upstream.lib.case_io",
    "numpy.linalg.tests.test_linalg": "tests.upstream.linalg.case_linalg",
    "numpy._core": "pcc_numpy._core",
    "numpy._core.numeric": "pcc_numpy",
    "numpy._core.numerictypes": "pcc_numpy._core",
    "numpy._core.umath": "pcc_numpy._ops",
    "numpy._core.multiarray": "pcc_numpy",
    "numpy._core.fromnumeric": "pcc_numpy",
    "numpy._core.shape_base": "pcc_numpy",
    "numpy._core.function_base": "pcc_numpy._functions",
    "numpy._core.arrayprint": "pcc_numpy._printing",
    "numpy._core.records": "pcc_numpy.rec",
    "numpy._core.overrides": "pcc_numpy.core.overrides",
    "numpy.lib._arraypad_impl": "pcc_numpy._padding",
    "numpy.lib._function_base_impl": "pcc_numpy._functions",
    "numpy.lib._index_tricks_impl": "pcc_numpy",
    "numpy.lib._nanfunctions_impl": "pcc_numpy._reductions",
    "numpy.lib._stride_tricks_impl": "pcc_numpy.lib.stride_tricks",
    "numpy.linalg._linalg": "pcc_numpy.linalg",
    "numpy.testing._private.utils": "pcc_numpy.testing",
}


def relocate(data, source_stem=None):
    """Relocate imports and qualified module identities using AST byte spans."""
    starts = [0]
    for line in data.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))
    edits = []

    def module_identity(target, values):
        if not (
            isinstance(target, ast.Attribute)
            and target.attr == "__module__"
            or isinstance(target, ast.Constant)
            and target.value == "__module__"
        ):
            return
        for rhs in values:
            if not isinstance(rhs, ast.Constant) or not isinstance(rhs.value, str):
                continue
            if rhs.value != "numpy" and not rhs.value.startswith("numpy."):
                continue
            start = starts[rhs.lineno - 1] + rhs.col_offset
            stop = starts[rhs.end_lineno - 1] + rhs.end_col_offset
            replacement = MODULES.get(rhs.value, "pcc_" + rhs.value)
            edits.append(
                (
                    start,
                    stop,
                    data[start:stop].replace(rhs.value.encode(), replacement.encode()),
                )
            )

    for node in ast.walk(ast.parse(data)):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values, strict=True):
                module_identity(key, [value])
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Map executable module names and distribution entry points.
            value = node.value
            if source_stem == "test_public_api":
                # Namespace checks construct paths for importlib, eval,
                # subprocesses and public module identity comparisons.
                if value == "numpy" or value.startswith("numpy."):
                    value = "pcc_" + value
                elif value == "import numpy; numpy.":
                    value = "import pcc_numpy; pcc_numpy."
            elif source_stem == "test_scripts":
                value = {"-mnumpy.f2py": "-mpcc_numpy.f2py", "f2py": "pcc-f2py"}.get(
                    value, value
                )
            elif (
                source_stem == "test_multiarray"
                and value.partition(":")[0] in {"numpy", "numpy.strings", "numpy.sin"}
                and ":" in value
            ):
                # Entry point modules are imported dynamically by the test.
                value = "pcc_" + value
            elif source_stem == "test_configtool" and value == "numpy-config":
                value = "pcc-numpy-config"
            elif source_stem == "test_numpy_config" and value.startswith(
                "numpy.__config__."
            ):
                value = "pcc_" + value
            if value != node.value:
                start = starts[node.lineno - 1] + node.col_offset
                stop = starts[node.end_lineno - 1] + node.end_col_offset
                edits.append(
                    (
                        start,
                        stop,
                        data[start:stop].replace(node.value.encode(), value.encode()),
                    )
                )
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "entry_points"
        ):
            for kw in node.keywords:
                if (
                    kw.arg == "name"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value == "numpy"
                ):
                    arg = kw.value
                    start = starts[arg.lineno - 1] + arg.col_offset
                    stop = starts[arg.end_lineno - 1] + arg.end_col_offset
                    edits.append(
                        (start, stop, data[start:stop].replace(b"numpy", b"pcc_numpy"))
                    )
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
            and any(isinstance(t, ast.Name) and t.id == "SCRIPT" for t in node.targets)
        ):
            arg = node.value
            start = starts[arg.lineno - 1] + arg.col_offset
            stop = starts[arg.end_lineno - 1] + arg.end_col_offset
            part = data[start:stop]
            code = arg.value.encode()
            replacement = re.sub(
                rb"(?m)^([ \t]*(?:from|import)[ \t]+)numpy(?=[. \t])",
                rb"\1pcc_numpy",
                code,
            )
            if replacement != code:
                edits.append((start, stop, part.replace(code, replacement, 1)))
        elif (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "code" for t in node.targets)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and node.value.func.attr == "dedent"
            and node.value.args
            and isinstance(node.value.args[0], ast.Constant)
        ):
            # The subprocess program is source code too. Limit replacements
            # to imports and module lookups, keeping result literals intact.
            arg = node.value.args[0]
            start = starts[arg.lineno - 1] + arg.col_offset
            stop = starts[arg.end_lineno - 1] + arg.end_col_offset
            part = data[start:stop]
            part = re.sub(
                rb"(?m)^([ \t]*(?:from|import)[ \t]+)numpy(?=[. \t])",
                rb"\1pcc_numpy",
                part,
            )
            part = re.sub(
                rb"""((?:find_spec\(|sys\.modules\[|\.startswith\()["'])numpy(?=["'])""",
                rb"\1pcc_numpy",
                part,
            )
            edits.append((start, stop, part))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "format"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "template"
        ):
            # Imports inserted on either side of another import in a
            # subprocess template are executable source, too.
            for keyword in node.keywords:
                arg = keyword.value
                if (
                    keyword.arg in ("before", "after")
                    and isinstance(arg, ast.Constant)
                    and isinstance(arg.value, str)
                    and arg.value.startswith("import numpy as ")
                ):
                    start = starts[arg.lineno - 1] + arg.col_offset
                    stop = starts[arg.end_lineno - 1] + arg.end_col_offset
                    edits.append(
                        (
                            start,
                            stop,
                            data[start:stop].replace(
                                b"import numpy ", b"import pcc_numpy ", 1
                            ),
                        )
                    )
        elif (
            source_stem
            and source_stem.startswith("test_")
            and isinstance(node, ast.Compare)
            and isinstance(node.left, ast.Constant)
            and node.left.value == source_stem
            and len(node.ops) == 1
            and isinstance(node.ops[0], ast.In)
            and isinstance(node.comparators[0], ast.Attribute)
            and node.comparators[0].attr == "filename"
        ):
            # Keep the warning's caller check tied to this file after renaming.
            arg = node.left
            start = starts[arg.lineno - 1] + arg.col_offset
            stop = starts[arg.end_lineno - 1] + arg.end_col_offset
            edits.append((start, stop, data[start:stop].replace(b"test_", b"case_", 1)))
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            start = starts[node.lineno - 1] + node.col_offset
            if not (node.module == "numpy" or node.module.startswith("numpy.")):
                continue
            name = node.module.encode()
            start = data.index(name, start)
            replacement = MODULES.get(node.module, "pcc_" + node.module)
            if node.module == "numpy._core.numeric" and all(
                x.name in ("normalize_axis_tuple", "normalize_axis_index")
                for x in node.names
            ):
                replacement = "pcc_numpy._axes"
            edits.append((start, start + len(name), replacement.encode()))
        elif (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.JoinedStr)
            and any(
                isinstance(t, ast.Name) and t.id == "WARNING_MARK_SPEC"
                for t in node.targets
            )
        ):
            arg = node.value
            start = starts[arg.lineno - 1] + arg.col_offset
            stop = starts[arg.end_lineno - 1] + arg.end_col_offset
            part = data[start:stop].replace(b":numpy.", b":pcc_numpy.")
            edits.append((start, stop, part))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "filterwarnings"
        ):
            # pytest resolves a fully-qualified warning class by import.
            for arg in node.args:
                if (
                    isinstance(arg, ast.Constant)
                    and isinstance(arg.value, str)
                    and ":numpy.exceptions." in arg.value
                ):
                    start = starts[arg.lineno - 1] + arg.col_offset
                    stop = starts[arg.end_lineno - 1] + arg.end_col_offset
                    edits.append(
                        (
                            start,
                            stop,
                            data[start:stop].replace(
                                b":numpy.exceptions.", b":pcc_numpy.exceptions."
                            ),
                        )
                    )
        elif isinstance(node, ast.Compare):
            module_identity(node.left, node.comparators)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "assert_equal"
            and len(node.args) >= 2
        ):
            module_identity(node.args[0], node.args[1:2])
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "pickle":
                    start = starts[alias.lineno - 1] + alias.col_offset
                    replacement = (
                        b"pcc_numpy._pickle"
                        if alias.asname
                        else b"pcc_numpy._pickle as pickle"
                    )
                    edits.append((start, start + len(alias.name), replacement))
                    continue
                if not (alias.name == "numpy" or alias.name.startswith("numpy.")):
                    continue
                start = starts[alias.lineno - 1] + alias.col_offset
                replacement = MODULES.get(alias.name, "pcc_" + alias.name)
                if not alias.asname:
                    if source_stem == "test_public_api" and alias.name == "numpy":
                        # eval() needs the package name as well as the source alias.
                        replacement += ", pcc_numpy as numpy"
                    else:
                        replacement += (
                            " as numpy"
                            if replacement == "pcc_numpy"
                            else ", pcc_numpy as numpy"
                        )
                edits.append((start, start + len(alias.name), replacement.encode()))
    for start, stop, text in sorted(edits, reverse=True):
        data = data[:start] + text + data[stop:]
    return data


def candidates(files):
    for name, data in sorted(files.items()):
        parts = name.split("/")
        if "tests" not in parts:
            continue
        if not (parts[0] == "tests" or len(parts) > 2 and parts[1] == "tests"):
            continue
        if parts[0] in ("f2py", "distutils", "_pyinstaller"):
            continue
        if parts[0] == "typing" and name != "typing/tests/test_runtime.py":
            continue
        area = "package" if parts[0] == "tests" else parts[0]
        path = Path(area, *parts[parts.index("tests") + 1 :])
        if path.suffix == ".py" and path.name != "__init__.py":
            if path.name.startswith("test"):
                path = path.with_name("case" + path.name[4:])
            yield name, path, relocate(data, Path(name).stem)
        elif "data" in parts and path.suffix in (
            ".csv",
            ".txt",
            ".npy",
            ".npz",
            ".fits",
            ".gz",
            ".pkl",
        ):
            yield name, path, data


def native_imports(tree):
    """List explicit imports of native NumPy helpers, including local imports."""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
            names.update(node.module + "." + a.name for a in node.names)
    return sorted(
        name
        for name in names
        if re.fullmatch(r"numpy\._core\._(?:\w+_tests|multiarray_umath|simd)", name)
    )


def inventory(files, write=False):
    locations = {}
    groups = dict(selected_tests())
    for name, path, data in candidates(files):
        target = DEST / path
        if write:
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes(data)
        if not target.exists() or target.read_bytes() != data:
            raise ValueError(f"Upstream test or fixture has drifted: {target}")
        locations[name] = target.relative_to(ROOT).as_posix()
    missing = set(groups) - {ROOT / t for t in locations.values()}
    if missing:
        raise ValueError(f"Unknown test modules: {missing}")
    table = io.StringIO()
    rows = csv.writer(table, delimiter="\t", lineterminator="\n")
    rows.writerow(
        [
            "source",
            "definitions",
            "target",
            "source_sha256",
            "target_sha256",
            "group",
            "native_imports",
        ]
    )
    for path, data in sorted(files.items()):
        if (
            path in locations
            or "tests" in path.split("/")
            and re.match(r"test.*\.py$", Path(path).name)
        ):
            count = "-"
            native = []
            if path.endswith(".py"):
                tree = ast.parse(data)
                native = native_imports(tree)
                count = sum(
                    isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and n.name.startswith("test")
                    for n in ast.walk(tree)
                )
            location = locations.get(path)
            target = ROOT / location if location else None
            if not target:
                group = "excluded"
            elif target.name.startswith("case_") and target.suffix == ".py":
                group = groups.get(target, "pending")
            else:
                group = "fixture"
            rows.writerow(
                [
                    path,
                    count,
                    location or "-",
                    hashlib.sha256(data).hexdigest(),
                    hashlib.sha256(target.read_bytes()).hexdigest() if target else "-",
                    group,
                    ",".join(native) or "-",
                ]
            )
    return table.getvalue()


# Each slow test iterates over many different batch shapes and strides.
# Assign by class after collection so every parameter, standalone function
# and newly added class belongs to exactly one part.
_LINALG_CLASSES = {
    "TestCond": "condition",
    "TestEig": "eigen",
    "TestEigvals": "eigen",
    "TestInv": "solve",
    "TestDet": "solve",
    "TestSolve": "solve",
    "TestSVD": "solve",
}


_OVERLAP_CASES = {
    "test_unary_ufunc_1d_manual": "unary",
    "test_binary_ufunc_1d_manual": "binary",
    "test_unary_ufunc_call_fuzz": "slices",
    "test_unary_ufunc_call_complex_fuzz": "complex",
    "test_binary_ufunc_reduce_fuzz": "reduce",
    "test_binary_ufunc_reduceat_fuzz": "reduceat",
    "test_binary_ufunc_accumulate_fuzz": "accumulate",
    "test_unary_gufunc_fuzz": "complex",
}


class TestPartition:
    cases = {}

    def __init__(self, part):
        self.part = part

    def bucket(self, item):
        return self.cases.get(item.originalname or item.name, "other")

    def pytest_collection_modifyitems(self, config, items):
        selected, other = [], []
        for item in items:
            group = self.bucket(item)
            (selected if group == self.part else other).append(item)
        config.hook.pytest_deselected(items=other)
        items[:] = selected


class LinalgPartition(TestPartition):
    cases = _LINALG_CLASSES

    def bucket(self, item):
        return self.cases.get(getattr(item.cls, "__name__", None), "other")


class OverlapPartition(TestPartition):
    cases = _OVERLAP_CASES


class GeneratorPartition(TestPartition):
    cases = {
        "test_integers_small_dtype_chisquared": "large",
        "test_p_extremely_small": "large",
        "test_vonmises_small": "large",
        "test_dirichlet_moderately_small_alpha": "dirichlet",
        "test_typical_cases": "hypergeometric",
    }


class MultiarrayPartition(TestPartition):
    cases = {
        "test_sort_float": "sort",
        "test_sort_float16": "sort",
        "test_sort_int": "sort",
        "test_sort_uint": "sort",
        "test_argsort_float": "sort",
        "test_argsort_int": "sort",
        "test_sort_largearrays": "sort",
        "test_argsort_largearrays": "sort",
        "test_partition_int": "partition",
        "test_partition_fp": "partition",
        "test_count_nonzero_all": "counts",
        "test_count_nonzero": "counts",
        "test_zeros_big": "counts",
        "test_accelerate_framework_sgemv_fix": "products",
        "test_shapes": "products",
    }


class UmathPartition(TestPartition):
    cases = {
        "test_exp_float32": "exp",
        "test_log_float32": "log",
        "test_sincos_float32": "sincos",
    }


def main():
    import argparse
    import importlib.util
    import os
    import sys

    if sys.version_info[:3] != (3, 15, 3):
        raise SystemExit(
            f"pcc-numpy requires Python 3.15.3, found {sys.version} at {sys.executable}"
        )

    parser = argparse.ArgumentParser(
        description="Run complete groups of Python tests without NumPy"
    )
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("part", nargs="?")
    args = parser.parse_args()
    partitions = {
        "linalg": (LinalgPartition, _LINALG_CLASSES),
        "overlap": (OverlapPartition, _OVERLAP_CASES),
        "umath": (UmathPartition, UmathPartition.cases),
        "multiarray": (MultiarrayPartition, MultiarrayPartition.cases),
        "generator": (GeneratorPartition, GeneratorPartition.cases),
    }
    plugins = []
    if args.part:
        if args.group not in partitions:
            parser.error(f"{args.group} does not run in parts")
        cls, mapping = partitions[args.group]
        if args.part not in {*mapping.values(), "other"}:
            parser.error(f"unknown {args.group} partition: {args.part}")
        plugins.append(cls(args.part))
    if args.group == "commands":
        import pcc_numpy

        if not pcc_numpy.testing.IS_INSTALLED:
            parser.error("Run commands with -I and an installed pcc-numpy wheel")
        # Child interpreters must resolve the installed wheel, too.
        os.chdir(ROOT / "tools")
    else:
        sys.path.insert(0, str(ROOT))
    if args.group == "platform":
        os.environ["PYTHONPATH"] = str(ROOT)
    if importlib.util.find_spec("numpy") is not None:
        parser.error("Use an isolated Python environment without NumPy")
    if args.group in {"iterators", "io", "regression", "ufunc", "multiarray"}:
        # Respect upstream resource guards for the largest allocations.
        os.environ.setdefault("NPY_AVAILABLE_MEM", "2GiB")
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    import pytest

    files = [str(path) for path, group in selected_tests() if group == args.group]
    # hypothesis.extra.numpy imports the package by its canonical name.
    # Limit the alias to isolated groups using those strategies.
    aliases = {}
    if args.group in (
        "display",
        "scalarmath",
        "statistics",
        "operations",
        "descriptors",
    ):
        import pcc_numpy as candidate
        import pcc_numpy._typing._nested_sequence
        import pcc_numpy.random
        import pcc_numpy.typing

        aliases = {
            "numpy": candidate,
            "numpy.typing": pcc_numpy.typing,
            "numpy._typing": pcc_numpy._typing,
            "numpy._typing._nested_sequence": pcc_numpy._typing._nested_sequence,
            "numpy.random": pcc_numpy.random,
        }
        sys.modules.update(aliases)
    try:
        status = pytest.main(
            ["--import-mode=importlib", "--tb=short", "-q", "-ra", *files],
            plugins=plugins,
        )
    finally:
        for name, module in aliases.items():
            if sys.modules.pop(name, None) is not module:
                raise RuntimeError(f"the Hypothesis provider for {name} changed")
    unexpected = [
        key for key in sys.modules if key == "numpy" or key.startswith("numpy.")
    ]
    if unexpected:
        raise RuntimeError(f"unexpected NumPy import: {unexpected}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
