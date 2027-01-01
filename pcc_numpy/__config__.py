"""Configuration of the Python backend and the running interpreter."""

from enum import Enum
import platform


class DisplayModes(Enum):
    stdout = "stdout"
    dicts = "dicts"


def show(mode="stdout"):
    from ._core._multiarray_umath import __cpu_baseline__, __cpu_dispatch__

    config = {
        "Compilers": {},
        "Machine Information": {"system": platform.system(), "cpu": platform.machine()},
        "Build Dependencies": {},
        "Python Information": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
        },
        "SIMD Extensions": {
            "baseline": list(__cpu_baseline__),
            "found": list(__cpu_dispatch__),
        },
    }
    if mode == DisplayModes.dicts.value:
        return config
    if mode != DisplayModes.stdout.value:
        raise AttributeError("Invalid mode, use stdout or dicts")
    import json

    print(json.dumps(config, indent=2))


show_config = show
