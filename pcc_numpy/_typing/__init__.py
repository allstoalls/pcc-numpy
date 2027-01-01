"""Internal typing helpers independent of NumPy's scalar hierarchy."""

from ._nbit_base import _8Bit, _16Bit, _32Bit, _64Bit, _96Bit, _128Bit

__all__ = ["_8Bit", "_16Bit", "_32Bit", "_64Bit", "_96Bit", "_128Bit"]

# Adapted from NumPy 2.4.4, numpy/_typing/_array_like.py. See licenses/NUMPY.txt.
from typing import Any, Protocol, TypeVar, runtime_checkable
from collections.abc import Callable, Collection
from ._nested_sequence import _NestedSequence as _NestedSequence

_DTypeT_co = TypeVar("_DTypeT_co", covariant=True)


@runtime_checkable
class _SupportsArray(Protocol[_DTypeT_co]):
    def __array__(self) -> Any: ...


@runtime_checkable
class _SupportsArrayFunc(Protocol):
    """A protocol class representing `~class.__array_function__`."""

    def __array_function__(
        self,
        func: Callable[..., Any],
        types: Collection[type[Any]],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> object: ...
