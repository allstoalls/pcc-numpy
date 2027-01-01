# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Resolve platform-specific scalar precision aliases when running under mypy."""

import sys
import warnings
from importlib import import_module

np = sys.modules[__package__.rpartition(".")[0]]
_MODULE = "pcc_numpy._typing"
__all__ = []


# numpy/typing/mypy_plugin.py
def _get_precision_dict() -> dict[str, str]:
    names = [
        ("_NBitByte", np.byte),
        ("_NBitShort", np.short),
        ("_NBitIntC", np.intc),
        ("_NBitIntP", np.intp),
        ("_NBitInt", np.int_),
        ("_NBitLong", np.long),
        ("_NBitLongLong", np.longlong),
        ("_NBitHalf", np.half),
        ("_NBitSingle", np.single),
        ("_NBitDouble", np.double),
        ("_NBitLongDouble", np.longdouble),
    ]
    ret: dict[str, str] = {}
    for name, typ in names:
        n = 8 * np.dtype(typ).itemsize
        ret[f"{_MODULE}._nbit.{name}"] = f"{_MODULE}._nbit_base._{n}Bit"
    return ret


def plugin(version):
    warnings.warn(
        "Use the public pcc_numpy.typing aliases directly.",
        DeprecationWarning,
        stacklevel=2,
    )
    # Only a mypy process needs its plugin API.
    base = import_module("mypy.plugin").Plugin
    aliases = _get_precision_dict()

    class PrecisionPlugin(base):
        def get_type_analyze_hook(self, fullname):
            if fullname in aliases:

                def precision(ctx):
                    return ctx.api.named_type(aliases[fullname])

                return precision
            return None

    return PrecisionPlugin
