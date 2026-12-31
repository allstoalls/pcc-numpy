# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause


import math

from .._globals import _NoValue


# numpy/_core/_internal.py
def _prod(a):
    p = 1
    for x in a:
        p *= x
    return p


def _gcd(a, b):
    """Calculate the greatest common divisor of a and b"""
    if not (math.isfinite(a) and math.isfinite(b)):
        raise ValueError(
            "Can only find greatest common divisor of "
            f'finite arguments, found "{a}" and "{b}"'
        )
    while b:
        a, b = b, a % b
    return a


def _lcm(a, b):
    return a // _gcd(a, b) * b


def array_ufunc_errmsg_formatter(dummy, ufunc, method, *inputs, **kwargs):
    """Format the error message for when __array_ufunc__ gives up."""
    args_string = ", ".join(
        [f"{arg!r}" for arg in inputs] + [f"{k}={v!r}" for k, v in kwargs.items()]
    )
    args = inputs + kwargs.get("out", ())
    types_string = ", ".join(repr(type(arg).__name__) for arg in args)
    return (
        "operand type(s) all returned NotImplemented from "
        f"__array_ufunc__({ufunc!r}, {method!r}, {args_string}): {types_string}"
    )


def array_function_errmsg_formatter(public_api, types):
    """Format the error message for when __array_ufunc__ gives up."""
    func_name = f"{public_api.__module__}.{public_api.__name__}"
    return (
        f"no implementation found for '{func_name}' on types that implement "
        f"__array_function__: {list(types)}"
    )


def _ufunc_doc_signature_formatter(ufunc):
    """Builds a signature string which resembles PEP 457"""

    # input arguments are simple
    if ufunc.nin == 1:
        in_args = "x"
    else:
        in_args = ", ".join(f"x{i + 1}" for i in range(ufunc.nin))

    # output arguments are both keyword or positional
    if ufunc.nout == 0:
        out_args = ", /, out=()"
    elif ufunc.nout == 1:
        out_args = ", /, out=None"
    else:
        out_args = "[, {positional}], / [, out={default}]".format(
            positional=", ".join(f"out{i + 1}" for i in range(ufunc.nout)),
            default=repr((None,) * ufunc.nout),
        )

    # keyword only args depend on whether this is a gufunc
    kwargs = ", casting='same_kind', order='K', dtype=None, subok=True"

    # NOTE: gufuncs may or may not support the `axis` parameter
    if ufunc.signature is None:
        kwargs = f", where=True{kwargs}[, signature]"
    else:
        kwargs += "[, signature, axes, axis]"

    # join all the parts together
    return f"{ufunc.__name__}({in_args}{out_args}, *{kwargs})"


def _ufunc_inspect_signature_builder(ufunc):
    """Builds a ``__signature__`` string."""

    from inspect import Parameter, Signature

    params = []

    # positional-only input parameters
    if ufunc.nin == 1:
        params.append(Parameter("x", Parameter.POSITIONAL_ONLY))
    else:
        params.extend(
            Parameter(f"x{i}", Parameter.POSITIONAL_ONLY)
            for i in range(1, ufunc.nin + 1)
        )

    # for the sake of simplicity, we only consider a single output parameter
    if ufunc.nout == 1:
        out_default = None
    else:
        out_default = (None,) * ufunc.nout
    params.append(
        Parameter("out", Parameter.POSITIONAL_OR_KEYWORD, default=out_default),
    )

    if ufunc.signature is None:
        params.append(Parameter("where", Parameter.KEYWORD_ONLY, default=True))
    else:
        # NOTE: not all gufuncs support the `axis` parameters
        params.append(Parameter("axes", Parameter.KEYWORD_ONLY, default=_NoValue))
        params.append(Parameter("axis", Parameter.KEYWORD_ONLY, default=_NoValue))
        params.append(Parameter("keepdims", Parameter.KEYWORD_ONLY, default=False))

    params.extend(
        (
            Parameter("casting", Parameter.KEYWORD_ONLY, default="same_kind"),
            Parameter("order", Parameter.KEYWORD_ONLY, default="K"),
            Parameter("dtype", Parameter.KEYWORD_ONLY, default=None),
            Parameter("subok", Parameter.KEYWORD_ONLY, default=True),
            Parameter("signature", Parameter.KEYWORD_ONLY, default=None),
        )
    )

    return Signature(params)
