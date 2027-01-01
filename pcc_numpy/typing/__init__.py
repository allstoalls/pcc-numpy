"""Precision markers."""

from .._typing._nbit_base import NBitBase

__all__ = ["NBitBase"]

from typing import Any, Union, TypeVar, Sequence, Protocol
from .. import generic, ndarray, dtype

_T = TypeVar("_T", bound=generic, covariant=True)


class _ArrayProvider(Protocol):
    def __array__(self, dtype: Any = ..., copy: bool | None = ...) -> ndarray: ...


ArrayLike = Union[
    bool, int, float, complex, str, bytes, Sequence[Any], ndarray, _ArrayProvider
]
DTypeLike = Union[None, str, type, dtype, tuple[Any, ...], list[Any], dict[str, Any]]
NDArray = ndarray[tuple[int, ...], dtype[_T]]
__all__ += ["ArrayLike", "DTypeLike", "NDArray"]
