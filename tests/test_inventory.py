"""Check the published inventory even on an offline, dependency-free checkout."""

import csv
import tempfile
import unittest
from pathlib import Path

from tools import numpy_inventory as inventory


def rows(name):
    with (inventory.DEST / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


class InventoryTests(unittest.TestCase):
    def test_pcc_python_version(self):
        import sys
        import tomllib

        target = (inventory.ROOT / ".python-version").read_text().strip()
        self.assertEqual(target, "3.15.3")
        project = tomllib.loads((inventory.ROOT / "pyproject.toml").read_text())[
            "project"
        ]
        self.assertEqual(project["requires-python"], "==" + target)
        self.assertEqual(sys.version_info[:3], (3, 15, 3), sys.executable)

    def test_archive_identity_and_partition(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "numpy-2.4.4.tar.gz")
            path.write_bytes(b"not the release")
            with self.assertRaisesRegex(ValueError, "original numpy"):
                inventory.verified_files(path)
        files = rows("files.tsv")
        self.assertEqual(len({r["path"] for r in files}), len(files))
        self.assertEqual(len(files), 1945)
        self.assertEqual(sum(r["path"].endswith(".py") for r in files), 516)
        self.assertEqual(
            len(files) + sum(int(r["regular_files"]) for r in rows("outside.tsv")), 8247
        )
        for r in files:
            self.assertEqual(inventory.disposition(r["path"]), r["action"])
        self.assertEqual(
            {r["path"] for r in rows("python.tsv")},
            {
                r["path"]
                for r in files
                if r["action"] in ("python-port", "copied", "relocated", "selected")
            },
        )

    def test_warning_filter_relocation_with_message(self):
        source = b'@pytest.mark.filterwarnings("ignore:legacy:numpy.exceptions.VisibleDeprecationWarning")\ndef check(): pass'
        self.assertEqual(
            inventory.numpy_upstream.relocate(source),
            source.replace(b":numpy.", b":pcc_numpy."),
        )

    def test_public_namespace_relocation(self):
        source = b'import numpy\nmodule = "numpy." + name\ns = "import numpy; numpy."\nother = "use numpy"'
        expected = b'import pcc_numpy, pcc_numpy as numpy\nmodule = "pcc_numpy." + name\ns = "import pcc_numpy; pcc_numpy."\nother = "use numpy"'
        self.assertEqual(
            inventory.numpy_upstream.relocate(source, "test_public_api"), expected
        )

    def test_module_assertion_relocation(self):
        source = b"assert_equal(np.fft.fft.__module__, 'numpy.fft')"
        self.assertEqual(
            inventory.numpy_upstream.relocate(source),
            source.replace(b"'numpy.fft'", b"'pcc_numpy.fft'"),
        )

    def test_ufunc_module_identity_in_metadata(self):
        source = b"metadata = {'__module__': 'numpy', 'other': 'numpy'}"
        expected = b"metadata = {'__module__': 'pcc_numpy', 'other': 'numpy'}"
        self.assertEqual(inventory.numpy_upstream.relocate(source), expected)

    def test_pickle_import_relocation(self):
        source = rb'import pickle; dt = b"cnumpy\ndtype\np0\n(S\'M8\'\nnumpy\n"'
        self.assertEqual(
            inventory.numpy_upstream.relocate(source),
            source.replace(b"import pickle", b"import pcc_numpy._pickle as pickle"),
        )

    def test_subprocess_import_relocation(self):
        source = b'code = textwrap.dedent("""\n    spec=find_spec("numpy")\n    from numpy.lib import recfunctions\n    print("numpy")\n""")'
        self.assertEqual(
            inventory.numpy_upstream.relocate(source),
            source.replace(b"numpy", b"pcc_numpy", 2),
        )

    def test_import_in_subprocess_template(self):
        source = (
            b'template.format(before="import numpy as np", after="", label="numpy")'
        )
        self.assertEqual(
            inventory.numpy_upstream.relocate(source),
            source.replace(b"import numpy ", b"import pcc_numpy "),
        )

    def test_warning_category_in_format_string(self):
        source = b'WARNING_MARK_SPEC = f"ignore:.*{msg}:numpy.ma.core.MaskedArrayFutureWarning"'
        self.assertEqual(
            inventory.numpy_upstream.relocate(source),
            source.replace(b":numpy.", b":pcc_numpy."),
        )

    def test_program_and_launcher_relocation(self):
        script = b'SCRIPT = """from numpy._core import a\nprint(1)"""'
        relocate = inventory.numpy_upstream.relocate
        self.assertEqual(
            relocate(script), script.replace(b"from numpy", b"from pcc_numpy")
        )
        entry = b"entry_points(group='pkg_config',name='numpy')"
        self.assertEqual(
            relocate(b"metadata." + entry),
            b"metadata." + entry.replace(b"'numpy'", b"'pcc_numpy'"),
        )
        argv = b"args=['-mnumpy.f2py','-v']"
        self.assertEqual(
            relocate(argv, "test_scripts"), argv.replace(b"-mnumpy", b"-mpcc_numpy")
        )
        self.assertEqual(relocate(argv, "test_other"), argv)
        entry = b'["numpy:", "numpy.strings:str_len", "functools:reduce", "numpy"]'
        self.assertEqual(
            relocate(entry, "test_multiarray"),
            b'["pcc_numpy:", "pcc_numpy.strings:str_len", "functools:reduce", "numpy"]',
        )
        self.assertEqual(relocate(entry, "test_other"), entry)

    def test_warning_source_file_relocation(self):
        source = b'assert "test_draw" in record.filename\nassert text == "test_draw"'
        self.assertEqual(
            inventory.numpy_upstream.relocate(source, "test_draw"),
            source.replace(b"test_draw", b"case_draw", 1),
        )
        self.assertEqual(
            inventory.numpy_upstream.relocate(source, "test_other"), source
        )

    def test_module_relocation(self):
        source = b'import numpy as np\nassert f.__module__ == "numpy.ma.extras"\nassert s == "numpy.ma.extras"'
        expected = b'import pcc_numpy as np\nassert f.__module__ == "pcc_numpy.ma.extras"\nassert s == "numpy.ma.extras"'
        self.assertEqual(inventory.numpy_upstream.relocate(source), expected)

    def test_linear_algebra_partition_coverage(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from tools.numpy_upstream import LinalgPartition

        names = ("TestCond", "TestSVD", "TestEig", "TestEig", "TestOther", None)
        nodes = [SimpleNamespace(cls=type(n, (), {}) if n else None) for n in names]
        seen = []
        for part in ("condition", "solve", "eigen", "other"):
            selected = list(nodes)
            LinalgPartition(part).pytest_collection_modifyitems(Mock(), selected)
            self.assertTrue(selected)
            seen.extend(selected)
        self.assertCountEqual(seen, nodes)

    def test_memory_overlap_partition_coverage(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from tools.numpy_upstream import OverlapPartition, _OVERLAP_CASES

        names = [*_OVERLAP_CASES, "test_new_case"]
        nodes = [SimpleNamespace(originalname=name, name=name) for name in names]
        seen = []
        for part in (
            "unary",
            "binary",
            "slices",
            "complex",
            "reduce",
            "reduceat",
            "accumulate",
            "other",
        ):
            selected = list(nodes)
            OverlapPartition(part).pytest_collection_modifyitems(Mock(), selected)
            self.assertTrue(selected)
            seen.extend(selected)
        self.assertCountEqual(seen, nodes)

    def test_universal_math_partition_coverage(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from tools.numpy_upstream import UmathPartition

        nodes = [
            SimpleNamespace(originalname="test_" + part + "_float32")
            for part in ("exp", "log", "sincos", "strided")
        ]
        seen = []
        for part in ("exp", "log", "sincos", "other"):
            selected = list(nodes)
            UmathPartition(part).pytest_collection_modifyitems(Mock(), selected)
            self.assertEqual(len(selected), 1)
            seen.extend(selected)
        self.assertCountEqual(seen, nodes)

    def test_multiarray_partition_coverage(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from tools.numpy_upstream import MultiarrayPartition

        nodes = [
            SimpleNamespace(originalname=name)
            for name in (*MultiarrayPartition.cases, "test_new_case")
        ]
        seen = []
        for part in ("sort", "partition", "counts", "products", "other"):
            selected = list(nodes)
            MultiarrayPartition(part).pytest_collection_modifyitems(Mock(), selected)
            self.assertTrue(selected)
            seen.extend(selected)
        self.assertCountEqual(seen, nodes)

    def test_generator_partition_coverage(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from tools.numpy_upstream import GeneratorPartition

        nodes = [
            SimpleNamespace(originalname=case)
            for case in (*GeneratorPartition.cases, "test_other")
        ]
        seen = []
        for part in ("large", "dirichlet", "hypergeometric", "other"):
            selected = list(nodes)
            GeneratorPartition(part).pytest_collection_modifyitems(Mock(), selected)
            self.assertTrue(selected)
            seen.extend(selected)
        self.assertCountEqual(seen, nodes)

    def test_upstream_tests(self):
        import hashlib
        from collections import Counter
        from tools import numpy_upstream

        records = rows("tests.tsv")
        counts = Counter(r["group"] for r in records)
        self.assertEqual(len(records) - counts["fixture"], 195)
        self.assertEqual(counts["excluded"], 51)
        self.assertEqual(sum(r["native_imports"] != "-" for r in records), 31)
        groups = dict(numpy_upstream.selected_tests())
        self.assertEqual(len(groups), sum(map(len, numpy_upstream.GROUPS.values())))
        targets = set()
        for row in records:
            if row["group"] == "excluded":
                self.assertEqual(row["target"], "-")
                continue
            path = inventory.ROOT / row["target"]
            self.assertTrue(path.is_relative_to(numpy_upstream.DEST))
            self.assertNotIn(path, targets)
            targets.add(path)
            self.assertEqual(
                hashlib.sha256(path.read_bytes()).hexdigest(),
                row["target_sha256"],
                path,
            )
            if path.suffix != ".py":
                self.assertEqual(row["target_sha256"], row["source_sha256"])
            if row["group"] != "fixture":
                self.assertEqual(row["group"], groups.get(path, "pending"))
        self.assertLessEqual(set(groups), targets)
        self.assertEqual(
            sum(
                int(r["definitions"])
                for r in records
                if r["group"] not in ("excluded", "fixture")
            ),
            6718,
        )

    def test_selection_and_licenses(self):
        selection = rows("reuse.tsv")
        self.assertEqual(
            len({(r["upstream"], r["symbol"]) for r in selection}), len(selection)
        )
        for r in selection:
            location = r["local"].split(":")
            path = inventory.ROOT / location[0]
            self.assertTrue(path.is_file())
            if r["symbol"] != "*":
                line = path.read_text().splitlines()[int(location[1]) - 1]
                self.assertRegex(line, rf"^(def|class) {r['symbol']}\b")
        for license in (
            "NUMPY.txt",
            "NUMPY-MA.txt",
            "NUMPY-RANDOM.txt",
            "PACKAGING.txt",
        ):
            self.assertTrue((inventory.ROOT / "licenses" / license).is_file())

    def test_api_names_and_slots(self):
        api = rows("api.tsv")
        self.assertEqual(len({(r["namespace"], r["name"]) for r in api}), len(api))
        top = {r["name"]: r for r in api if r["namespace"] == "numpy"}
        self.assertEqual(len(top), 497)
        self.assertGreater(len(api) - len(top), 1380)
        self.assertEqual(
            [
                (r["namespace"], r["name"])
                for r in api
                if r["local_kind"] != r["upstream_kind"]
            ],
            [],
        )
        self.assertEqual(top["add"]["upstream_kind"], "ufunc")
        self.assertEqual(top["add"]["local_kind"], "ufunc")
        self.assertEqual(
            {name: r["upstream_kind"] for name, r in top.items()},
            {name: r["local_kind"] for name, r in top.items()},
        )
        slots = rows("c-api.tsv")
        index = {(r["table"], r["slot"]): r["symbol"] for r in slots}
        self.assertEqual(len(index), len(slots))
        self.assertEqual(index["Array", "2"], "PyArray_Type")
        self.assertEqual(index["Array", "321"], "PyArray_BoolDType")
        self.assertEqual(index["Array", "368"], "PyArray_ComplexAbstractDType")
        self.assertEqual(index["UFunc", "0"], "PyUFunc_Type")
        self.assertNotIn(("Array", "1"), index)

    def test_native_inputs_are_distinct_from_tools(self):
        cases = {
            "random/_bounded_integers.pyx.in": "rewrite",
            "fft/pocketfft/pocketfft_hdronly.h": "rewrite",
            "fft/pocketfft/pocketfft_demo.cc": "reference-test",
            "_core/src/umath/loops.c.src": "rewrite",
            "_core/include/numpy/arrayobject.h": "abi-contract",
            "random/src/pcg64/pcg64-benchmark.c": "reference-test",
            "_core/src/umath/svml/linux/avx512/svml_z0_log_d_la.s": "optimization-reference",
            "f2py/f2py2e.py": "tooling",
        }
        for name, action in cases.items():
            self.assertEqual(inventory.disposition(name), action)
