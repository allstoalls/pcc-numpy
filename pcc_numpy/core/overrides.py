"""Compatibility import path for Python array dispatch."""

from .._dispatch import (
    ARRAY_FUNCTIONS,
    _get_implementing_args as _get_implementing_args,
    array_function_dispatch,
    verify_matching_signatures as verify_matching_signatures,
)

__all__ = ["ARRAY_FUNCTIONS", "array_function_dispatch"]
