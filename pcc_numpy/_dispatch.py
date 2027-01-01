"""Python array-function dispatch for ported array helpers."""

from functools import wraps
from ._array import ndarray

ARRAY_FUNCTIONS = set()


def array_function_dispatch(
    dispatcher, module=None, verify=True, docs_from_dispatcher=False
):
    def decorate(implementation):
        @wraps(implementation)
        def public(*args, **kwargs):
            operands = dispatcher(*args, **kwargs)
            candidates = {}
            for x in operands:
                if type(x) is not ndarray and hasattr(type(x), "__array_function__"):
                    candidates.setdefault(type(x), x)
            if dispatcher is _like and "like" in kwargs:
                like = kwargs.pop("like")
                if (
                    like is not None
                    and not candidates
                    and not isinstance(like, ndarray)
                ):
                    raise TypeError("like must implement the array-function protocol")
            if not candidates:
                return implementation(*args, **kwargs)
            types = tuple(sorted(candidates, key=lambda t: -len(t.__mro__)))
            for cls in types:
                value = candidates[cls].__array_function__(public, types, args, kwargs)
                if value is not NotImplemented:
                    return value
            if all(issubclass(t, ndarray) for t in types):
                return implementation(*args, **kwargs)
            raise TypeError(f"no implementation found for {public.__name__}")

        if module:
            public.__module__ = module
        ARRAY_FUNCTIONS.add(public)
        return public

    return decorate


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
            if name == "histogram2d":
                from ._statistics import _histogram2d_dispatcher

                dispatcher = _histogram2d_dispatcher
            wrapped[original] = array_function_dispatch(dispatcher)(original)
        namespace[name] = wrapped[original]
