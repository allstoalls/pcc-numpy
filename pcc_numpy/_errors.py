"""Floating-point error policy scoped to the active Python context."""

import warnings
from contextvars import ContextVar

_MODES = ("ignore", "warn", "raise", "call", "print", "log")
_STATE = ContextVar(
    "pcc_numpy_errors",
    default={"divide": "warn", "invalid": "warn", "over": "warn", "under": "ignore"},
)
_CALLBACK = ContextVar("pcc_numpy_callback", default=None)
_FLAGS = {"divide": 1, "over": 2, "under": 4, "invalid": 8}
_TEXT = {
    "divide": "divide by zero",
    "invalid": "invalid value",
    "over": "overflow",
    "under": "underflow",
}


def geterr():
    return _STATE.get().copy()


def seterr(all=None, divide=None, over=None, under=None, invalid=None):
    old = geterr()
    new = old.copy()
    for key, mode in (
        ("divide", divide),
        ("over", over),
        ("under", under),
        ("invalid", invalid),
    ):
        if mode is None:
            mode = all
        if mode is not None:
            if mode not in _MODES:
                raise ValueError("invalid error mode")
            new[key] = mode
    _STATE.set(new)
    return old


def geterrcall():
    return _CALLBACK.get()


def seterrcall(func):
    if func is not None and not callable(func) and not hasattr(func, "write"):
        raise ValueError("expected a callable or a writer")
    old = geterrcall()
    _CALLBACK.set(func)
    return old


class errstate:
    def __init__(self, **options):
        self.options = options
        self.active = False

    def __enter__(self):
        if self.active:
            raise TypeError("Cannot enter `np.errstate` twice")
        options = self.options.copy()
        callback = options.pop("call", geterrcall())
        self.before = seterr(**options)
        try:
            self.old_call = seterrcall(callback)
        except Exception:
            seterr(**self.before)
            raise
        self.active = True

    def __exit__(self, *args):
        seterr(**self.before)
        seterrcall(self.old_call)

    def __call__(self, func):
        from functools import wraps

        @wraps(func)
        def wrapped(*args, **kwargs):
            with errstate(**self.options):
                return func(*args, **kwargs)

        return wrapped


def report(flags, name):
    for flag, bit in _FLAGS.items():
        if flag not in flags:
            continue
        action = _STATE.get()[flag]
        message = f"{_TEXT[flag]} encountered in {name}"
        if action == "raise":
            raise FloatingPointError(message)
        if action == "warn":
            warnings.warn(message, RuntimeWarning, stacklevel=3)
        if action == "print":
            import sys

            print("Warning: " + message, file=sys.stderr)
        if action == "call":
            geterrcall()(_TEXT[flag], bit)
        if action == "log":
            geterrcall().write("Warning: " + message + "\n")
