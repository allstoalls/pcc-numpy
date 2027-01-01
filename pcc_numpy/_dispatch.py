# Adapted from NumPy 2.4.4, numpy/_core/overrides.py. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Python array-function dispatch for ported array helpers."""

from collections import namedtuple
import functools
import inspect
from types import MethodType
from ._utils._inspect import getargspec
from ._array import ndarray


ARRAY_FUNCTIONS = set()
ArgSpec = namedtuple("ArgSpec", "args varargs keywords defaults")


def _get_implementing_args(operands):
    """A subclass gets the first chance to override a parent implementation."""
    ordered = []
    seen = set()
    for obj in operands:
        cls = type(obj)
        if cls in seen or not hasattr(cls, "__array_function__"):
            continue
        if len(ordered) == 64:
            raise TypeError("maximum number of distinct argument types is 64")
        seen.add(cls)
        for i, prior in enumerate(ordered):
            if issubclass(cls, type(prior)):
                ordered.insert(i, obj)
                break
        else:
            ordered.append(obj)
    return ordered


# NumPy exposes these constructors as built-in functions. When used as
# class attributes they keep the same argument list as at module scope.
_UNBOUND_CONSTRUCTORS = frozenset(
    "array asarray asanyarray ascontiguousarray asfortranarray arange empty "
    "frombuffer fromfile fromiter fromstring zeros".split()
)


class _ArrayFunctionDispatcher:
    def __init__(self, dispatcher, implementation):
        self._dispatcher = dispatcher
        self._implementation = implementation

    def __get__(self, instance, owner=None):
        if (
            instance is None
            or self._dispatcher is _like
            and self.__name__ in _UNBOUND_CONSTRUCTORS
        ):
            return self
        return MethodType(self, instance)

    def __repr__(self):
        return repr(self._implementation)

    def __reduce__(self):
        return self.__qualname__

    def __call__(self, *args, **kwargs):
        dispatcher = self._dispatcher
        if dispatcher is None:
            if not args:
                raise TypeError("missing required like argument")
            like, *other = args
            args = tuple(other)
            operands = (like,)
        elif dispatcher is _like:
            like = kwargs.pop("like", None)
            if like is None:
                return self._implementation(*args, **kwargs)
            if not hasattr(type(like), "__array_function__"):
                raise TypeError(
                    "The `like` argument must be an array-like that implements the `__array_function__` protocol."
                )
            inspect.signature(self._implementation).bind(*args, **kwargs)
            operands = (like,)
        else:
            try:
                operands = dispatcher(*args, **kwargs)
            except TypeError as error:
                if (
                    error.__traceback__.tb_next is None
                    and error.args
                    and isinstance(error.args[0], str)
                ):
                    message = error.args[0].replace(
                        dispatcher.__qualname__, self.__qualname__, 1
                    )
                    raise TypeError(message) from None
                raise
        candidates = _get_implementing_args(operands)
        if not candidates or len(candidates) == 1 and type(candidates[0]) is ndarray:
            return self._implementation(*args, **kwargs)
        types = tuple(type(x) for x in candidates)
        for candidate in candidates:
            value = candidate.__array_function__(self, types, args, kwargs)
            if value is not NotImplemented:
                return value
        raise TypeError(
            f"no implementation found for '{self.__module__}.{self.__name__}' on types that implement __array_function__: {types}"
        )


def verify_matching_signatures(implementation, dispatcher):

    implementation_spec = ArgSpec(*getargspec(implementation))
    dispatcher_spec = ArgSpec(*getargspec(dispatcher))

    if (
        implementation_spec.args != dispatcher_spec.args
        or implementation_spec.varargs != dispatcher_spec.varargs
        or implementation_spec.keywords != dispatcher_spec.keywords
        or (bool(implementation_spec.defaults) != bool(dispatcher_spec.defaults))
        or (
            implementation_spec.defaults is not None
            and len(implementation_spec.defaults) != len(dispatcher_spec.defaults)
        )
    ):
        raise RuntimeError(
            "implementation and dispatcher for %s have "
            "different function signatures" % implementation
        )

    if implementation_spec.defaults is not None:
        if dispatcher_spec.defaults != (None,) * len(dispatcher_spec.defaults):
            raise RuntimeError(
                "dispatcher functions can only use None for default argument values"
            )


def array_function_dispatch(
    dispatcher=None, module=None, verify=True, docs_from_dispatcher=False
):

    def decorator(implementation):
        if verify:
            if dispatcher is not None:
                verify_matching_signatures(implementation, dispatcher)
            else:
                # Using __code__ directly similar to verify_matching_signature
                co = implementation.__code__
                last_arg = co.co_argcount + co.co_kwonlyargcount - 1
                last_arg = co.co_varnames[last_arg]
                if last_arg != "like" or co.co_kwonlyargcount == 0:
                    raise RuntimeError(
                        "__array_function__ expects `like=` to be the last "
                        "argument and a keyword-only argument. "
                        f"{implementation} does not seem to comply."
                    )

        if docs_from_dispatcher and dispatcher.__doc__ is not None:
            doc = inspect.cleandoc(dispatcher.__doc__)
            implementation.__doc__ = doc

        public_api = _ArrayFunctionDispatcher(dispatcher, implementation)
        functools.update_wrapper(public_api, implementation)

        if not verify and not getattr(implementation, "__text_signature__", None):
            public_api.__signature__ = inspect.signature(dispatcher)

        if module is not None:
            public_api.__module__ = module

        ARRAY_FUNCTIONS.add(public_api)

        return public_api

    return decorator


def _operands(*args, **kwargs):
    for value in args:
        yield value
    yield from kwargs.values()


def _sequence(*args, **kwargs):
    for x in _operands(*args, **kwargs):
        if isinstance(x, (list, tuple)):
            yield from x
        else:
            yield x


def _like(*args, **kwargs):
    return (kwargs.get("like"),)


def install(namespace, names):
    """Register supported exports after all their local dependencies exist."""
    constructors = set(
        "array asarray asanyarray ascontiguousarray asfortranarray arange empty eye frombuffer fromfile fromfunction fromiter fromstring full genfromtxt identity loadtxt ones require tri zeros".split()
    )
    sequences = set(
        "block choose column_stack concat concatenate dstack hstack multi_dot select stack vstack".split()
    )
    wrapped = {}
    for name in names:
        original = namespace[name]
        if original not in wrapped:
            dispatcher = (
                _like
                if name in constructors
                else _sequence
                if name in sequences
                else _operands
            )
            if name == "block":
                from ._construction import _block_dispatcher

                dispatcher = _block_dispatcher
            if name == "histogram2d":
                from ._statistics import _histogram2d_dispatcher

                dispatcher = _histogram2d_dispatcher
            public = _ArrayFunctionDispatcher(dispatcher, original)
            functools.update_wrapper(public, original)
            public.__module__ = namespace["__name__"]
            if name in {"empty_like", "concatenate"}:
                original.__text_signature__ = str(inspect.signature(original))
            elif name in {
                "inner",
                "where",
                "lexsort",
                "can_cast",
                "min_scalar_type",
                "result_type",
                "dot",
                "vdot",
                "bincount",
                "ravel_multi_index",
                "unravel_index",
                "copyto",
                "putmask",
                "packbits",
                "unpackbits",
                "shares_memory",
                "may_share_memory",
                "is_busday",
                "busday_offset",
                "busday_count",
                "datetime_as_string",
            }:
                public.__signature__ = inspect.signature(original)
            ARRAY_FUNCTIONS.add(public)
            wrapped[original] = public
        namespace[name] = wrapped[original]
