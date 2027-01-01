"""Low-level text parsing for file and record inputs."""

import os
from contextlib import nullcontext


def _open(f, mode, encoding):
    if not isinstance(f, (str, bytes, os.PathLike)):
        return nullcontext(f)
    name = os.fsdecode(f)
    if name.endswith(".gz"):
        from gzip import open as opener
    elif name.endswith(".bz2"):
        from bz2 import open as opener
    else:
        opener = open
    return opener(f, mode + "t", encoding=encoding if encoding != "bytes" else "latin1")


def _parse(s, dt):
    if dt.kind == "b":
        if s.lower() in ("true", "false"):
            return s.lower() == "true"
        return bool(int(s))
    if dt.kind in "iu":
        return int(s)
    if dt.kind == "f":
        return dt.convert(s)
    if dt.kind == "c":
        return complex(s)
    return dt.convert(s)
