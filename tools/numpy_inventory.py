"""Build the NumPy 2.4.4 migration inventory from the PyPI archive and a reference wheel."""

import argparse
import ast
import csv
import hashlib
import importlib
import inspect
import io
import re
import sys
import tarfile
import types
import warnings
from collections import Counter
from pathlib import Path

if __package__:
    from . import numpy_upstream
else:
    import numpy_upstream

ROOT = Path(__file__).resolve().parents[1]
VERSION = "2.4.4"
ARCHIVE_SHA256 = "2d390634c5182175533585cc89f3608a4682ccb173cc9bb940b2881c8d6f8fa0"
DEST = ROOT / "docs" / f"numpy-{VERSION}"
PACKAGE = ROOT / "pcc_numpy"

# Keep the selection explicit. A new file with the same name is not proof of reuse.
COPIES = set(
    """
    exceptions.py _expired_attrs_2_0.py _core/_exceptions.py _core/_string_helpers.py core/_utils.py
    _core/printoptions.py _utils/__init__.py _utils/_convertions.py _utils/_inspect.py
    _utils/_pep440.py _typing/_shape.py _typing/_nbit.py _typing/_char_codes.py
    _typing/_nested_sequence.py testing/_private/extbuild.py
    lib/user_array.py f2py/symbolic.py
""".split()
)
LIB_MODULE = {'__module__ = "numpy.lib"': '__module__ = "pcc_numpy.lib"'}
RELOCATIONS = {
    "lib/_user_array_impl.py": {
        "from numpy._core import (": "from .. import (",
        "from numpy._core.overrides import set_module": "from .._utils import set_module",
        '@set_module("numpy.lib.user_array")': '@set_module("pcc_numpy.lib.user_array")',
    },
    "testing/print_coercion_tables.py": {
        "import numpy as np": 'import sys\nnp = sys.modules[__package__.rpartition(".")[0]]',
        "from numpy._core.": "from .._core.",
    },
    "_configtool.py": {
        "from .lib._utils_impl import get_include": "from ._configuration import get_include"
    },
    "_core/_dtype.py": {
        "import numpy as np": 'import sys\nnp = sys.modules[__package__.rpartition(".")[0]]'
    },
    "_core/_dtype_ctypes.py": {
        "import numpy as np": 'import sys\nnp = sys.modules[__package__.rpartition(".")[0]]'
    },
    "lib/mixins.py": {
        "from numpy._core import umath as um": "from .._core import umath as um"
    },
    "lib/_version.py": LIB_MODULE,
    "lib/_arrayterator_impl.py": LIB_MODULE,
    "lib/_datasource.py": {
        "from numpy._utils import": "from .._utils import",
        "@set_module('numpy.": "@set_module('pcc_numpy.",
    },
    "_globals.py": {
        '@_set_module("numpy")': '@_set_module("pcc_numpy")',
        "from numpy._core._internal": "from ._core._internal",
        "Reloading numpy.": "Reloading pcc_numpy.",
    },
    "_typing/_nbit_base.py": {
        "from numpy._utils": "from .._utils",
        '@set_module("numpy.': '@set_module("pcc_numpy.',
    },
}
# The six series families share their upstream Python implementations.
for _module in "polynomial polyutils _polybase chebyshev hermite hermite_e laguerre legendre".split():
    RELOCATIONS[f"polynomial/{_module}.py"] = {
        "\nimport numpy as np\n": "\nimport sys\nnp = sys.modules[__package__.rpartition('.')[0]]\n",
    }
RELOCATIONS["polynomial/polyutils.py"][
    "from numpy._core.multiarray import dragon4_positional, dragon4_scientific"
] = "from .._printing import format_float_positional as dragon4_positional, format_float_scientific as dragon4_scientific"
RELOCATIONS["polynomial/polynomial.py"]["from numpy._core.overrides import"] = (
    "from ..core.overrides import"
)
RELOCATIONS["polynomial/__init__.py"] = {
    "from numpy._pytesttester import PytestTester\n\ntest = PytestTester(__name__)\ndel PytestTester": "def test(*args, **kwargs):\n    from .. import test as run\n    return run(*args, **kwargs)"
}
RELOCATIONS["matrixlib/__init__.py"] = RELOCATIONS["polynomial/__init__.py"].copy()
RELOCATIONS["testing/overrides.py"] = {
    "import numpy._core.umath as _umath": "from .. import _ops as _umath",
    "from numpy import ufunc": "from .. import ufunc",
    "from numpy._core.overrides import": "from ..core.overrides import",
    "from numpy.lib import recfunctions": "from ..lib import recfunctions",
}
RELOCATIONS["ma/testutils.py"] = {
    "import numpy as np": "import sys\nnp = sys.modules[__package__.rpartition('.')[0]]",
    "import numpy._core.umath as umath": "from .. import _ops as umath",
    "import numpy.testing": "from .. import testing",
    "from numpy import ndarray": "from .. import ndarray",
    "from numpy.testing import": "from ..testing import",
}
# Map individual definitions even when several upstream modules feed one local file.
SELECTION = [
    ("_core/numeric", "_core/numeric", "_frombuffer"),
    ("_typing/_array_like", "_typing/__init__", "_SupportsArray _SupportsArrayFunc"),
    ("lib/_nanfunctions_impl", "_reductions", "_nan_mask _replace_nan"),
    (
        "_core/overrides",
        "_dispatch",
        "verify_matching_signatures array_function_dispatch",
    ),
    ("_core/numeric", "_comparison", "allclose isclose array_equal"),
    (
        "_core/einsumfunc",
        "_core/einsumfunc",
        "_flop_count _compute_size_by_dict _find_contraction _optimal_path "
        "_parse_possible_contraction _update_other_results _greedy_path _parse_einsum_input einsum_path "
        "_parse_eq_to_pure_multiplication _parse_eq_to_batch_matmul",
    ),
    (
        "lib/_format_impl",
        "lib/format",
        "_check_version magic read_magic _wrap_header _wrap_header_guess_version _write_array_header "
        "write_array_header_1_0 write_array_header_2_0 _read_bytes isfileobj",
    ),
    ("_core/records", "rec/__init__", "find_duplicate"),
    (
        "ctypeslib/_ctypeslib",
        "ctypeslib",
        "_num_fromflags _flags_fromnum _ndptr _concrete_ndptr ndpointer "
        "_ctype_ndarray _get_scalar_type_map _ctype_from_dtype_scalar "
        "_ctype_from_dtype_subarray _ctype_from_dtype_structured _ctype_from_dtype "
        "as_ctypes_type as_array",
    ),
    (
        "_core/defchararray",
        "char",
        "array asarray chararray multiply partition rpartition",
    ),
    (
        "ma/core",
        "ma/core",
        "MaskedArrayFutureWarning _deprecate_argsort_axis doc_note MAError MaskError "
        "_recursive_fill_value _get_dtype_of default_fill_value _extremum_fill_value "
        "minimum_fill_value maximum_fill_value _recursive_set_fill_value "
        "_check_fill_value set_fill_value get_fill_value common_fill_value filled "
        "get_masked_subclass getdata fix_invalid is_string_or_list_of_strings "
        "_DomainCheckInterval _DomainTan _DomainSafeDivide _DomainGreater "
        "_DomainGreaterEqual _MaskedUFunc _MaskedUnaryOperation "
        "_MaskedBinaryOperation _DomainedBinaryOperation "
        "_replace_dtype_fields_recursive _replace_dtype_fields make_mask_descr "
        "getmask getmaskarray is_mask _shrink_mask make_mask make_mask_none "
        "_recursive_mask_or mask_or flatten_mask _check_mask_axis masked_where "
        "masked_greater masked_greater_equal masked_less masked_less_equal "
        "masked_not_equal masked_equal masked_inside masked_outside masked_object "
        "masked_values masked_invalid _MaskedPrintOption _recursive_printoption "
        "_recursive_filled flatten_structured_array _arraymethod MaskedIterator "
        "MaskedArray _mareconstruct mvoid isMaskedArray MaskedConstant array "
        "is_masked _extrema_operation min max ptp _frommethod take power argsort sort "
        "compressed concatenate diag left_shift right_shift put putmask transpose "
        "reshape resize ndim shape size diff where choose round_ _mask_propagate dot "
        "inner outer _convolve_or_correlate correlate convolve allequal allclose "
        "asarray asanyarray fromfile fromflex _convert2ma append",
    ),
    ("ma/extras", "ma/extras", "issequence flatten_inplace _covhelper"),
    ("_core/arrayprint", "_core/arrayprint", "BoolFormat"),
    (
        "_core/fromnumeric",
        "_manipulation",
        "_wrapfunc reshape squeeze shape ndim size transpose swapaxes matrix_transpose ravel",
    ),
    ("_core/numeric", "_axes", "normalize_axis_tuple"),
    ("_core/numeric", "_numbers", "base_repr binary_repr"),
    ("_core/numeric", "_manipulation", "moveaxis rollaxis"),
    ("_core/numeric", "_grid", "indices fromfunction outer identity"),
    ("_core/numeric", "_selection", "argwhere flatnonzero"),
    ("lib/_index_tricks_impl", "_selection", "ix_"),
    (
        "lib/_index_tricks_impl",
        "_index_helpers",
        "nd_grid MGridClass OGridClass AxisConcatenator RClass CClass",
    ),
    ("lib/_shape_base_impl", "_index_helpers", "apply_along_axis apply_over_axes"),
    ("lib/_function_base_impl", "_selection", "extract place select"),
    (
        "lib/_shape_base_impl",
        "_selection",
        "_make_along_axis_idx take_along_axis put_along_axis",
    ),
    ("lib/_index_tricks_impl", "_triangular", "fill_diagonal"),
    (
        "lib/_twodim_base_impl",
        "_triangular",
        "diag diagflat tri tril triu mask_indices tril_indices triu_indices tril_indices_from triu_indices_from",
    ),
    ("_core/einsumfunc", "_products", "bmm_einsum einsum"),
    ("_core/numeric", "_tensor", "tensordot"),
    ("lib/_shape_base_impl", "_tensor", "kron"),
    ("_core/_dtype", "_core/numerictypes", "_kind_name"),
    (
        "_core/numerictypes",
        "_core/numerictypes",
        "issubclass_ maximum_sctype issctype obj2sctype sctype2char",
    ),
    (
        "_core/_internal",
        "_core/_internal",
        "_missing_ctypes _Stream _dtype_from_pep3118 __dtype_from_pep3118 _fix_names _add_trailing_padding _prod _gcd _lcm array_ufunc_errmsg_formatter array_function_errmsg_formatter _ufunc_doc_signature_formatter _ufunc_inspect_signature_builder",
    ),
    ("_core/records", "_core/records", "get_remaining_size"),
    ("_core/shape_base", "_shape", "atleast_1d atleast_2d atleast_3d"),
    ("_core/shape_base", "_stack", "hstack vstack stack"),
    ("_core/shape_base", "_manipulation", "unstack"),
    (
        "lib/_shape_base_impl",
        "_manipulation",
        "expand_dims array_split split hsplit vsplit dsplit",
    ),
    ("lib/_shape_base_impl", "_stack", "column_stack dstack"),
    ("lib/_shape_base_impl", "lib/_shape_base_impl", "get_array_wrap"),
    ("lib/_twodim_base_impl", "_shape", "fliplr flipud"),
    ("lib/_twodim_base_impl", "_grid", "eye"),
    (
        "lib/_index_tricks_impl",
        "_indexing",
        "IndexExpression ndindex ndenumerate diag_indices",
    ),
    ("lib/_index_tricks_impl", "_grid", "diag_indices_from"),
    ("lib/_function_base_impl", "_manipulation", "flip rot90"),
    ("lib/_function_base_impl", "_numbers", "iterable"),
    ("lib/_function_base_impl", "_sorting", "sort_complex digitize"),
    (
        "lib/_arraysetops_impl",
        "_sets",
        "unique UniqueAllResult UniqueCountsResult UniqueInverseResult unique_all "
        "unique_counts unique_inverse unique_values isin union1d setdiff1d setxor1d intersect1d",
    ),
    ("lib/_type_check_impl", "_manipulation", "real imag"),
    (
        "lib/_iotools",
        "lib/_iotools",
        "_decode_line _is_string_like _is_bytes_like has_nested_fields LineSplitter NameValidator str2bool ConverterError ConverterLockError ConversionWarning flatten_dtype StringConverter easy_dtype",
    ),
    ("lib/_utils_impl", "lib/_utils_impl", "safe_eval"),
    ("fft/_helper", "fft/__init__", "fftfreq rfftfreq"),
    (
        "linalg/_linalg",
        "linalg/__init__",
        "LinAlgError _assert_2d outer diagonal trace matmul tensordot matrix_transpose vecdot "
        "multi_dot _multi_dot_three _multi_dot_matrix_chain_order _multi_dot",
    ),
    (
        "lib/_type_check_impl",
        "_math_extra",
        "mintypecode real_if_close iscomplex isreal common_type typename nan_to_num _getmaxmin",
    ),
    ("lib/_ufunclike_impl", "_math_extra", "isposinf isneginf fix"),
    (
        "lib/_function_base_impl",
        "_functions",
        "append angle asarray_chkfinite blackman hanning hamming bartlett kaiser sinc piecewise meshgrid diff gradient trapezoid unwrap _arg_trim_zeros trim_zeros _chbevl _i0_1 _i0_2 i0 interp _lerp",
    ),
    ("_core/numeric", "_array", "isscalar"),
    ("_core/numeric", "_functions", "roll cross correlate convolve"),
    ("_core/function_base", "_functions", "linspace geomspace logspace"),
    ("lib/_shape_base_impl", "_functions", "row_stack"),
    ("lib/_arraysetops_impl", "_functions", "ediff1d"),
    ("lib/_twodim_base_impl", "_functions", "vander"),
    ("_core/fromnumeric", "_math_extra", "around round clip"),
    ("_core/_methods", "_math_extra", "_clip"),
    ("_core/numeric", "_math_extra", "array_equiv"),
    ("_core/numeric", "_construction", "isfortran"),
    ("_core/fromnumeric", "_construction", "repeat resize"),
    ("lib/_function_base_impl", "_construction", "copy insert delete"),
    ("lib/_shape_base_impl", "_construction", "tile"),
    (
        "_core/shape_base",
        "_construction",
        "_block_format_index _block_check_depths_match _atleast_nd _accumulate _concatenate_shapes _block_info_recursion _block _block_dispatcher block _block_setup _block_slicing _block_concatenate",
    ),
    ("_core/_asarray", "_construction", "require"),
    (
        "lib/_function_base_impl",
        "_iteration",
        "vectorize _parse_gufunc_signature _update_dim_sizes _parse_input_dimensions _calculate_shapes _create_arrays _get_vectorize_dtype",
    ),
    ("lib/_function_base_impl", "_reductions", "average median"),
    ("lib/_utils_impl", "_statistics", "_median_nancheck"),
    (
        "lib/_function_base_impl",
        "_statistics",
        "cov corrcoef _median _weights_are_valid _ureduce percentile quantile _quantile_unchecked _quantile_is_valid _compute_virtual_index _get_gamma _get_gamma_mask _discrete_interpolation_to_boundaries _closest_observation _inverted_cdf _quantile_ureduce_func _get_indexes _quantile",
    ),
    (
        "lib/_nanfunctions_impl",
        "_statistics",
        "_remove_nan_1d nanpercentile nanquantile _nanquantile_unchecked _nanquantile_ureduce_func _nanquantile_1d",
    ),
    ("lib/_twodim_base_impl", "_statistics", "_histogram2d_dispatcher histogram2d"),
    (
        "lib/_histograms_impl",
        "_statistics",
        "_hist_bin_auto _hist_bin_sqrt _hist_bin_sturges _hist_bin_rice _hist_bin_scott _hist_bin_fd _hist_bin_doane _hist_bin_stone _get_outer_edges histogram_bin_edges histogram histogramdd",
    ),
    (
        "lib/_arraypad_impl",
        "_padding",
        "_round_if_needed _slice_at_axis _view_roi _pad_simple _set_pad_area _get_edges _get_linear_ramps _get_stats _set_reflect_both _set_wrap_both _as_pairs pad",
    ),
    (
        "lib/_polynomial_impl",
        "_polynomials",
        "polyder polyint polyadd polysub polymul polyval polydiv poly roots polyfit _raise_power poly1d",
    ),
    ("matrixlib/defmatrix", "_classes", "matrix asmatrix bmat"),
    ("_core/records", "_classes", "record recarray"),
    (
        "lib/_npyio_impl",
        "lib/_npyio_impl",
        "_ensure_ndmin_ndarray_check_param _ensure_ndmin_ndarray _check_nonneg_int _preprocess_comments _read loadtxt savetxt fromregex genfromtxt recfromtxt recfromcsv",
    ),
    (
        "lib/_npyio_impl",
        "_io",
        "BagObj zipfile_factory NpzFile load save savez savez_compressed _savez",
    ),
    ("_core/memmap", "_io", "memmap"),
    (
        "_core/arrayprint",
        "_printing",
        "set_printoptions get_printoptions _set_printoptions _make_options_dict printoptions array2string array_repr array_str format_float_scientific format_float_positional _leading_trailing _object_format repr_format str_format _get_formatdict _get_format_function _recursive_guard _array2string _extendLine _extendLine_pretty _formatArray _none_or_positive_arg FloatingFormat IntegerFormat ComplexFloatingFormat _TimelikeFormat DatetimeFormat TimedeltaFormat SubArrayFormat StructuredVoidFormat _void_scalar_to_string dtype_is_implied dtype_short_repr _array_repr_implementation _guarded_repr_or_str _array_str_implementation",
    ),
    ("_array_api_info", "_configuration", "__array_namespace_info__"),
    ("lib/_utils_impl", "_configuration", "show_runtime get_include info"),
    ("_core/_ufunc_config", "_configuration", "getbufsize setbufsize"),
    (
        "lib/_scimath_impl",
        "emath",
        "_tocomplex _fix_real_lt_zero _fix_int_lt_zero _fix_real_abs_gt_1 sqrt log log2 logn log10 power arccos arcsin arctanh",
    ),
    ("fft/_helper", "fft/__init__", "fftshift ifftshift"),
    (
        "fft/_pocketfft",
        "fft/__init__",
        "_swap_direction fft ifft rfft irfft hfft ihfft _cook_nd_args _raw_fftnd fftn ifftn fft2 ifft2 rfftn rfft2 irfftn irfft2",
    ),
    (
        "linalg/_linalg",
        "linalg/__init__",
        "_assert_stacked_square cross matrix_power tensorinv tensorsolve matrix_norm vector_norm",
    ),
    (
        "lib/_stride_tricks_impl",
        "lib/stride_tricks",
        "DummyArray sliding_window_view _broadcast_shape",
    ),
    (
        "lib/recfunctions",
        "lib/recfunctions",
        "_get_fieldspec _zip_dtype _zip_descr get_names get_names_flat get_fieldstructure flatten_descr recursive_fill_fields assign_fields_by_name apply_along_fields require_fields",
    ),
    (
        "ma/extras",
        "ma/extras",
        "_ezclump clump_masked clump_unmasked flatnotmasked_edges",
    ),
    (
        "testing/_private/utils",
        "testing/_support",
        "_no_tracing KnownFailureException IgnoreException assert_string_equal print_assert_equal runstring rundocs decorate_methods tempdir temppath clear_and_catch_warnings suppress_warnings break_cycles run_threaded _gen_alignment_data build_err_msg assert_approx_equal requires_memory check_free_memory _parse_size _get_mem_available _get_glibc_version",
    ),
    (
        "lib/_format_impl",
        "lib/format",
        "header_data_from_array_1_0 read_array_header_1_0 read_array_header_2_0",
    ),
    ("matlib", "matlib", "rand randn repmat eye"),
    (
        "lib/_format_impl",
        "lib/format",
        "dtype_to_descr descr_to_dtype _read_array_header write_array read_array open_memmap",
    ),
    ("lib/_utils_impl", "lib/format", "drop_metadata"),
    ("lib/_array_utils_impl", "lib/array_utils", "byte_bounds"),
    (
        "lib/recfunctions",
        "lib/recfunctions",
        "merge_arrays drop_fields rec_drop_fields rename_fields append_fields rec_append_fields repack_fields structured_to_unstructured unstructured_to_structured stack_arrays find_duplicates join_by rec_join",
    ),
    ("lib/_stride_tricks_impl", "lib/stride_tricks", "as_strided"),
    (
        "_core/records",
        "rec/__init__",
        "format_parser fromarrays fromrecords fromstring fromfile array",
    ),
    (
        "ma/extras",
        "ma/extras",
        "count_masked masked_all masked_all_like apply_along_axis apply_over_axes average median compress_nd compress_rowcols compress_rows compress_cols mask_rowcols mask_rows mask_cols ediff1d unique in1d isin cov corrcoef ndenumerate notmasked_edges flatnotmasked_contiguous notmasked_contiguous vander polyfit",
    ),
    (
        "ma/mrecords",
        "ma/mrecords",
        "MaskedRecords fromarrays fromrecords fromtextfile addfield",
    ),
    ("_core/function_base", "lib/__init__", "add_newdoc"),
    ("matlib", "matlib", "empty ones zeros identity"),
    ("fft/_pocketfft", "fft/__init__", "_raw_fft"),
    (
        "testing/_private/utils",
        "testing/__init__",
        "_assert_valid_refcount assert_ assert_equal assert_almost_equal assert_array_compare assert_array_equal assert_array_almost_equal assert_array_less check_support_sve assert_raises assert_raises_regex measure assert_allclose assert_array_almost_equal_nulp assert_array_max_ulp assert_warns assert_no_warnings assert_no_gc_cycles nulp_diff _integer_repr integer_repr _assert_warns_context _assert_no_warnings_context _assert_no_gc_cycles_context",
    ),
    (
        "linalg/_linalg",
        "linalg/_decomp",
        "_makearray isComplexType _multi_svd_norm solve inv cholesky qr eigvals eigvalsh eig eigh svd svdvals cond matrix_rank pinv slogdet det lstsq norm",
    ),
    ("typing/mypy_plugin", "typing/mypy_plugin", "_get_precision_dict"),
]


def verified_files(archive):
    with archive.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Expected the original numpy-2.4.4.tar.gz from PyPI")
        handle.seek(0)
        docs = {}
        outside = Counter()
        prefix = f"numpy-{VERSION}/"
        with tarfile.open(fileobj=handle, mode="r:gz") as tar:
            for item in tar:
                if not item.isfile():
                    continue
                if not item.name.startswith(prefix):
                    raise ValueError(item.name)
                path = item.name.removeprefix(prefix)
                if path == "LICENSE.txt":
                    if (
                        tar.extractfile(item).read()
                        != (ROOT / "licenses/NUMPY.txt").read_bytes()
                    ):
                        raise ValueError("NumPy notice differs from the archive")
                if not path.startswith("numpy/"):
                    outside[path.split("/")[0] if "/" in path else "root"] += 1
                    continue
                name = path.removeprefix("numpy/")
                if name in docs:
                    raise ValueError(f"duplicate path: {name}")
                docs[name] = tar.extractfile(item).read()
    return docs, outside


def component(path):
    # Use the source directory and stem to separate calculation from transport.
    stem = Path(path).name
    first = path.split("/")[0]
    if first in {"fft", "linalg", "random", "polynomial", "ma", "f2py", "distutils"}:
        return first
    if first in {"typing", "_typing"}:
        return "typing"
    if first in {"strings", "char"} or "string" in path or "chararray" in stem:
        return "strings"
    if first in {"rec"} or "records" in stem or "recfunction" in stem:
        return "records"
    if first in {"matrixlib", "matlib.py"}:
        return "matrix"
    if (
        first == "ctypeslib"
        or path.startswith(("_core/include/", "__init__."))
        and path.endswith((".h", ".pxd", ".h.in"))
    ):
        return "abi"
    if "textreading" in path or re.search(
        r"iotools|format_impl|npyio|datasource|memmap|^format\.", stem
    ):
        return "io"
    if "npysort" in path or "binsearch" in stem or "partition" in stem:
        return "sort"
    if any(
        k in path
        for k in ("simd", "highway", "svml", "cpu_dispatch", "cpu_features", "cpuinfo")
    ):
        return "simd"
    if re.search("vdot|blas|einsum|matmul|xerbla", stem):
        return "products"
    if "npymath" in path or re.search(
        r"half|fpmath|float_status|longdouble|dragon4", stem
    ):
        return "math"
    if "datetime" in path:
        return "time"
    if re.search("reduction|calculation|_methods|nanfunctions|histograms", stem):
        return "reduce"
    if "umath" in path or "ufunc" in path:
        return "ufunc"
    if re.search(
        r"types|dtype|descriptor|scalar|cast|getlimits|coercion|convert_datatype", stem
    ):
        return "dtype"
    if re.search(
        r"iter|mapping|shape|selection|stride|index|sequence|assign|overlap", stem
    ):
        return "index"
    if first in {"lib", "_utils"}:
        return "lib"
    if first in {"_core", "core"}:
        return "array"
    return "package"


def disposition(path):
    parts = path.split("/")
    name = parts[-1]
    if "LICENSE" in name or name == "COPYING":
        return "notice"
    if path in COPIES:
        return "copied"
    if path in RELOCATIONS:
        return "relocated"
    if path in {s + ".py" for s, _, _ in SELECTION}:
        return "selected"
    if (
        set(parts) & {"tests", "test", "examples", "_examples", "benchmarks", "testing"}
        or "_tests." in name
        or name
        in {"conftest.py", "_pytesttester.py", "testutils.py", "_scaled_float_dtype.c"}
        or name.endswith(
            (
                "_test.cc",
                "_test.h",
                "-bench.py",
                "_demo.cc",
                "-benchmark.c",
                "-test-data-gen.c",
            )
        )
    ):
        return "reference-test"
    if (
        parts[0] in {"_build_utils", "f2py", "distutils", "_pyinstaller"}
        or "code_generators" in parts
    ):
        return "tooling"
    if name.endswith(".pyi") or name == "py.typed":
        return "type-contract"
    if path.startswith(
        ("_core/src/common/pythoncapi-compat/", "linalg/lapack_lite/")
    ) and name.endswith(".py"):
        return "tooling"
    if name in {
        "version.py",
        "_configtool.py",
        "_distributor_init.py",
        "cversions.py",
        "dummymodule.c",
        "check_longdouble.c",
        "feature_detection_misc.h",
        "feature_detection_stdio.h",
        "__config__.py.in",
    }:
        return "tooling"
    if set(parts) & {"doc", "docs"} or name.startswith("_add_newdocs"):
        return "documentation"
    if path.endswith(".py"):
        return "python-port"
    if name == "pocketfft_hdronly.h":
        return "rewrite"
    if name.endswith((".orig.c", ".orig.h")):
        return "support"
    if (
        name.endswith((".pxd", ".pxd.in", ".h.in"))
        or path.startswith("_core/include/numpy/")
        and name.endswith(".h")
    ):
        return "abi-contract"
    if path.startswith(
        (
            "_core/src/highway/",
            "_core/src/umath/svml/",
            "_core/src/npysort/x86-simd-sort/",
            "_core/src/common/simd/",
            "_core/src/_simd/",
        )
    ):
        return "optimization-reference"
    if name.endswith(
        (".c", ".cpp", ".cc", ".pyx", ".pyx.in", ".c.src", ".cpp.src", ".inc.src", ".s")
    ):
        return "rewrite"
    if name.endswith((".h", ".hpp", ".h.src", ".inc")):
        return "internal-header"
    return "support"


def imports(tree):
    paths = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            paths.update(a.name for a in n.names)
        if isinstance(n, ast.ImportFrom):
            if n.module:
                paths.add("." * n.level + n.module)
            else:
                paths.update("." * n.level + a.name for a in n.names)
    return sorted(paths)


def definitions(tree):
    nodes = list(tree.body)
    for node in tree.body:
        # NumPy declares ctypes adapters at module scope under an import guard.
        if isinstance(node, ast.If) and ast.unparse(node.test) == "ctypes is not None":
            nodes.extend(node.body)
    return {n.name: n for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef))}


def body(node):
    # Compare implementations without source locations, outer decorators or docstrings.
    clone = ast.parse(ast.unparse(node)).body[0]
    clone.decorator_list = []
    for n in ast.walk(clone):
        if (
            isinstance(n, (ast.FunctionDef, ast.ClassDef))
            and ast.get_docstring(n) is not None
        ):
            n.body.pop(0)
    return ast.dump(clone)


def ziggurat_tables(header):
    """Extract only the numerical lookup tables used by the Python samplers."""
    rows = [
        '"""Ziggurat constants from NumPy 2.4.4 random/src/distributions/ziggurat_constants.h.',
        "",
        "See licenses/NUMPY-RANDOM.txt for the NumPy and Julia notices.",
        '"""',
    ]
    arrays = re.findall(r"static const \w+ (\w+)\[\] = \{(.*?)\};", header, re.S)
    if len(arrays) != 12:
        raise ValueError("expected twelve Ziggurat tables")
    for name, body in arrays:
        values = []
        for literal in body.split(","):
            token = literal.strip()
            if not token:
                continue
            if name.startswith("k"):
                v = hex(int(token.rstrip("UL"), 0))
            else:
                v = repr(float(token.rstrip("fF")))
            values.append(v)
        if len(values) != 256:
            raise ValueError(f"invalid Ziggurat table {name}")
        rows.extend(["", name + " = ("])
        for i in range(0, 256, 3):
            rows.append("    " + ", ".join(values[i : i + 3]) + ",")
        rows.append(")")
    return "\n".join(rows) + "\n"


def reuse(files):
    header = files["random/src/distributions/ziggurat_constants.h"].decode()
    if (PACKAGE / "_ziggurat.py").read_text() != ziggurat_tables(header):
        raise ValueError("Ziggurat tables differ from NumPy")
    # Verify the numerical jump table independently of the Python implementation.
    header = files["random/src/mt19937/mt19937-jump.h"].decode()
    words = re.findall(r"(\d+)UL", header.split("poly_coef[624]")[1])
    expected = "".join(f"{int(v):08x}" for v in words[::-1])
    table = (PACKAGE / "_mt_jump.py").read_text()
    if (
        len(words) != 624
        or "".join(re.findall(r'"([a-f0-9]{1,72})"', table)) != expected
    ):
        raise ValueError("MT19937 jump table differs from NumPy")
    notices = (ROOT / "licenses/NUMPY-RANDOM.txt").read_text()
    for name in ("mt19937", "sfc64", "philox", "pcg64", "distributions"):
        license_text = files[f"random/src/{name}/LICENSE.md"].decode()
        if (
            "\n".join(line.rstrip() for line in license_text.splitlines()).strip()
            not in notices
        ):
            raise ValueError(f"Missing {name} license")
    if files["ma/LICENSE"] != (ROOT / "licenses/NUMPY-MA.txt").read_bytes():
        raise ValueError("Masked array notice differs from the NumPy archive")
    packaging_notice = (ROOT / "licenses/PACKAGING.txt").read_text()
    comments = re.sub(r"(?m)^# ?", "", files["_utils/_pep440.py"].decode())
    if not packaging_notice.strip() or packaging_notice not in comments:
        raise ValueError("Check the embedded packaging license")
    rows = []
    for path in sorted(COPIES | RELOCATIONS.keys()):
        content = files[path].decode()
        for old, new in RELOCATIONS.get(path, {}).items():
            if old not in content:
                raise ValueError(f"Missing relocation in {path}: {old}")
            content = content.replace(old, new)
        if content.encode() != (PACKAGE / path).read_bytes():
            raise ValueError(f"Local copy differs from declared transfer: {path}")
        rows.append((path, "*", disposition(path), "pcc_numpy/" + path))
    for origin, target, names in SELECTION:
        src, dst = origin + ".py", target + ".py"
        original = definitions(ast.parse(files[src]))
        local = definitions(ast.parse((PACKAGE / dst).read_bytes()))
        for name in names.split():
            a, b = original[name], local[name]
            kind = "same-body" if body(a) == body(b) else "adapted"
            rows.append(
                (f"{src}:{a.lineno}", name, kind, f"pcc_numpy/{dst}:{b.lineno}")
            )
    return sorted(rows)


def c_api(files):
    path = "_core/code_generators/numpy_api.py"
    for n in ast.parse(files[path]).body:
        if not isinstance(n, ast.Assign) or not isinstance(n.value, ast.Dict):
            continue
        kind = n.targets[0].id
        table = "Array" if kind.startswith("multiarray") else "UFunc"
        for key, val in zip(n.value.keys, n.value.values, strict=True):
            if key.value == "__unused_indices__":
                continue
            yield table, val.elts[0].value, key.value, kind, f"{path}:{key.lineno}"
    # The public DType slots are reserved by the generator and defined in this header.
    path = "_core/include/numpy/_public_dtype_api_table.h"
    for lineno, line in enumerate(files[path].decode().splitlines(), 1):
        if not line.startswith("#define ") or "PyArray_API" not in line:
            continue
        match = re.search(r"PyArray_API(?: \+ (\d+)\))?\[(\d+)\]", line)
        offset, slot = match.groups()
        yield (
            "Array",
            int(offset or 0) + int(slot),
            line.split()[1],
            "public_dtype",
            f"{path}:{lineno}",
        )


# A concrete first acceptance case per work area, shared by the report and TSV.
WORK = {
    "array": (
        "Array objects and storage",
        "Preserve ownership, array protocols and flags when a base dies before a view.",
    ),
    "index": (
        "Indexing and iteration",
        "Test advanced indexing, overlapping writes, strides, masks and iterator writeback.",
    ),
    "dtype": (
        "Scalars and casting",
        "Compare promotion, byte order, overflow and safe casting for all scalar pairs.",
    ),
    "ufunc": (
        "Ufunc dispatch and kernels",
        "Compare loop selection, out, where, errors, NaNs and signed zero on strided inputs.",
    ),
    "reduce": (
        "Reductions",
        "Check axis tuples, accumulation dtype, empty inputs and cancellation error in sum.",
    ),
    "products": (
        "Matrix products and contractions",
        "Check dot, einsum and batched matmul across layouts, then measure compiled kernels.",
    ),
    "sort": (
        "Ordering and selection",
        "Compare stable ties, NaNs, partitions, indices and search boundaries.",
    ),
    "math": (
        "Floating-point primitives",
        "Check half conversion, infinities, subnormals, rounding and shortest decimal output.",
    ),
    "time": ("Dates and times", "Round-trip units, NaT and business-day calendars."),
    "strings": (
        "Strings",
        "Check variable-width UTF-8 storage, missing values and casts.",
    ),
    "io": (
        "File formats and text input",
        "Round-trip endian-sensitive NPY data and parse delimited text with missing values.",
    ),
    "abi": (
        "Extension interfaces",
        "Load an unchanged extension and verify shape, strides, writes and object lifetime.",
    ),
    "simd": (
        "CPU selection and vectorization",
        "Compare generated vector code with the scalar loop on tails and unaligned views.",
    ),
    "random": (
        "Random sampling",
        "Match seed sequences, generator state round trips, streams and distributions.",
    ),
    "fft": (
        "Fourier transforms",
        "Verify odd and even real and complex round trips, axis selection and normalization.",
    ),
    "linalg": (
        "Linear algebra",
        "Check residuals, batched shapes, singular errors and convergence for solvers and factorizations.",
    ),
    "polynomial": (
        "Polynomials",
        "Match coefficient order, evaluation and fitting for each basis.",
    ),
    "ma": (
        "Masked arrays",
        "Check mask propagation, missing values, fill values and shared views.",
    ),
    "records": (
        "Records",
        "Check field offsets, nested dtypes, aligned layouts and attribute access.",
    ),
    "matrix": (
        "Matrix subclasses",
        "Validate constructor, matrix multiplication and subclass propagation.",
    ),
    "lib": (
        "Higher-level helpers",
        "Restore array manipulation, statistics and text helpers as their primitives land.",
    ),
    "typing": (
        "Type contracts",
        "Resolve annotations against local array and scalar types.",
    ),
    "package": (
        "Package exports",
        "Check names and aliases without accidentally importing NumPy.",
    ),
}


def implementation(obj, np):
    if inspect.ismodule(obj):
        return "namespace"
    if isinstance(obj, np.ufunc):
        return "ufunc"
    if isinstance(
        obj, (property, types.GetSetDescriptorType, types.MemberDescriptorType)
    ):
        return "attribute"
    if inspect.isclass(obj):
        return "class"
    if callable(obj):
        return "callable"
    return "value"


def public_rows():
    import numpy as np

    if sys.version_info[:3] != (3, 15, 3):
        raise ValueError(
            f"Use Python 3.15.3 for the reference, found {sys.version} at {sys.executable}"
        )
    if np.__version__ != VERSION:
        raise ValueError(f"Need NumPy {VERSION}, found {np.__version__}")
    sys.path.insert(0, str(ROOT))
    try:
        import pcc_numpy as local
    finally:
        sys.path.pop(0)
    if Path(local.__file__).resolve().parent != PACKAGE:
        raise ValueError("Expected the checkout")
    scopes = [""] + sorted(
        key for key in np.__all__ if inspect.ismodule(getattr(np, key))
    )
    scopes += """
        lib.array_utils lib.format lib.introspect lib.mixins lib.npyio lib.recfunctions
        lib.scimath lib.stride_tricks ma.core ma.extras ma.mrecords polynomial.chebyshev
        polynomial.hermite polynomial.hermite_e polynomial.laguerre polynomial.legendre
        polynomial.polynomial polynomial.polyutils testing.overrides version typing.mypy_plugin matlib
    """.split()
    classes = """
        ndarray dtype ufunc flatiter nditer broadcast generic
        random.Generator random.RandomState random.BitGenerator random.SeedSequence
        random.MT19937 random.PCG64 random.PCG64DXSM random.Philox random.SFC64
        ma.MaskedArray recarray record
    """.split()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        warnings.simplefilter("ignore", PendingDeprecationWarning)
        for scope in sorted(set(scopes + classes)):
            parent = np
            here = local
            if scope:
                for key in scope.split("."):
                    parent = getattr(parent, key, None)
                    if parent is None:
                        parent = importlib.import_module("numpy." + scope)
                    here = getattr(here, key, None)
            names = getattr(parent, "__all__", None)
            if scope == "matlib":
                names = "empty ones zeros eye identity rand randn repmat".split()
            elif scope == "typing.mypy_plugin":
                names = ["plugin"]
                here = importlib.import_module("pcc_numpy.typing.mypy_plugin")
            elif scope == "lib.format" or names is None or scope in classes:
                names = [n for n in dir(parent) if not n.startswith("_")]
            for name in sorted(set(names)):
                obj = getattr(parent, name)
                kind = implementation(obj, np)
                local_kind = "missing"
                if here is not None and hasattr(here, name):
                    local_kind = implementation(getattr(here, name), local)
                where = "-"
                target = inspect.unwrap(obj)
                if inspect.isfunction(target):
                    p = Path(target.__code__.co_filename).resolve()
                    rel = (
                        p.relative_to(Path(np.__file__).parent.resolve())
                        if p.is_relative_to(Path(np.__file__).parent.resolve())
                        else None
                    )
                    if rel is not None:
                        where = f"{rel.as_posix()}:{target.__code__.co_firstlineno}"
                yield (
                    "numpy." + scope if scope else "numpy",
                    name,
                    kind,
                    local_kind,
                    where,
                )


def tsv(headers, rows):
    stream = io.StringIO()
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(rows)
    return stream.getvalue()


def inventory(files, outside):
    source_rows = []
    python_rows = []
    work = {}
    selected = {}
    for source, _, names in SELECTION:
        selected.setdefault(source + ".py", set()).update(names.split())
    for path, data in sorted(files.items()):
        action = disposition(path)
        area = component(path)
        source_rows.append((path, action, area, len(data)))
        if action in {"selected", "python-port", "copied", "relocated"}:
            tree = ast.parse(data)
            deps = [n for n in imports(tree) if n.startswith((".", "numpy"))]
            pending = sorted(set(definitions(tree)) - selected.get(path, set()))
            if action in {"copied", "relocated"}:
                pending = []
            python_rows.append(
                (path, action, area, ",".join(deps) or "-", ",".join(pending) or "-")
            )
        if action == "rewrite":
            if area not in WORK:
                raise ValueError(f"No acceptance check for {path}")
            work.setdefault(area, []).append(path)
    abi = sorted(c_api(files))
    if len({r[:2] for r in abi}) != len(abi):
        raise ValueError("Duplicate C API slots")
    reused = reuse(files)
    api = list(public_rows())
    top = [r for r in api if r[0] == "numpy"]
    counts = Counter(row[1] for row in source_rows)
    kinds = Counter(r[2] for r in reused)
    lines = [
        "# NumPy 2.4.4 migration inventory",
        "",
        "Generated by [tools/numpy_inventory.py](../../tools/numpy_inventory.py). See the [scope and reproduction notes](../migration.md).",
        "",
        f"The PyPI archive contains {len(files) + sum(outside.values()):,} regular files. [files.tsv](files.tsv) covers all {len(files):,} files under `numpy/`, including {sum(p.endswith('.py') for p in files)} Python files. The other {sum(outside.values()):,} files are grouped in [outside.tsv](outside.tsv).",
        "",
        "## Python reuse",
        "",
        f"[reuse.tsv](reuse.tsv) records {counts['copied']} identical modules, {counts['relocated']} modules with namespace changes and {kinds['same-body'] + kinds['adapted']} definitions from {counts['selected']} more files. Of these definitions, {kinds['same-body']} have the same body after removing docstrings and outer decorators. The other {kinds['adapted']} have local adaptations.",
        "",
        f"[python.tsv](python.tsv) lists dependencies and remaining top-level definitions. {counts['python-port']} Python modules still need their dependencies or package wiring. Selected files can also contain pending definitions.",
        "",
        f"[api.tsv](api.tsv) lists {len(api):,} names across {len(set(r[0] for r in api))} scopes. {sum(r[3] != 'missing' for r in top)} of {len(top)} top-level names resolve locally. {sum(r[2] == r[3] for r in api if r[0] != 'numpy'):,} of {len(api) - len(top):,} submodule and class entries match by category. Presence alone says nothing about signature, dtype, numerical accuracy or speed.",
        "",
        "[tests.tsv](tests.tsv) pairs the upstream Python tests and data with import-relocated copies, checksums and [test groups](../upstream-tests.md).",
        "",
        "## Pure Python rewrite checklist",
        "",
        f"Review the behavior of the {counts['rewrite']} implementation files below. A file can contain many kernels and a single Python implementation can cover several files. Existing partial implementations still need validation.",
        "",
        "Area | Source files | First acceptance check",
        "--- | ---: | ---",
    ]
    for area, (title, case) in WORK.items():
        if area in work:
            lines.append(f"[{title}](#{area}) | {len(work[area])} | {case}")
    lines.extend(
        [
            "",
            "## Extension compatibility",
            "",
            f"[c-api.tsv](c-api.tsv) identifies {len(abi)} named C API slots, including the public DType table. No slot is marked compatible. The first consumer test must retain a base array and mutate a strided view across the boundary.",
            "",
            f"Also review the {counts['abi-contract']} interface files, {counts['internal-header']} internal headers and {counts['optimization-reference']} vectorization reference files in [files.tsv](files.tsv). These include declarations, inline behavior, platform choices and third-party kernels.",
            "",
        ]
    )
    for area, (title, case) in WORK.items():
        if area in work:
            lines.extend([f"### {area}", "", title, ""])
            lines.extend(
                f"- [ ] [`{p}`](https://github.com/numpy/numpy/blob/v{VERSION}/numpy/{p})"
                for p in work[area]
            )
            lines.append("")
    return {
        "README.md": "\n".join(lines),
        "files.tsv": tsv(["path", "action", "area", "bytes"], source_rows),
        "outside.tsv": tsv(["outside_numpy", "regular_files"], sorted(outside.items())),
        "python.tsv": tsv(
            [
                "path",
                "action",
                "area",
                "upstream_internal_imports",
                "remaining_definitions",
            ],
            python_rows,
        ),
        "reuse.tsv": tsv(["upstream", "symbol", "transfer", "local"], reused),
        "c-api.tsv": tsv(["table", "slot", "symbol", "group", "source"], abi),
        "api.tsv": tsv(
            ["namespace", "name", "upstream_kind", "local_kind", "python_definition"],
            api,
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sdist", type=Path)
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail for stale reports without writing them",
    )
    parser.add_argument(
        "--copy-tests",
        action="store_true",
        help="Regenerate import-relocated Python tests and byte-identical data",
    )
    args = parser.parse_args()
    if args.check and args.copy_tests:
        parser.error("cannot update tests in check mode")
    files, outside = verified_files(args.sdist)
    test_records = numpy_upstream.inventory(files, write=args.copy_tests)
    reports = inventory(files, outside)
    reports["tests.tsv"] = test_records
    if args.check:
        stale = [
            name
            for name, data in reports.items()
            if not (DEST / name).is_file()
            or (DEST / name).read_bytes() != data.encode()
        ]
        if stale:
            parser.error("outdated reports: " + ", ".join(stale))
        print("NumPy inventory matches source, reference API and local code.")
    else:
        DEST.mkdir(exist_ok=True, parents=True)
        for name, data in reports.items():
            (DEST / name).write_bytes(data.encode())


if __name__ == "__main__":
    main()
