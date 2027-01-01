"""Read simple Fortran subroutine declarations and write signature files in Python."""

import os
import re
from pathlib import Path

__all__ = ["get_include", "run_main"]


def get_include():
    return os.path.join(os.path.dirname(__file__), "include")


def run_main(comline_list):
    """Generate a .pyf signature for free-form subroutine declarations with -h."""
    args = list(comline_list)
    if "-h" not in args:
        raise NotImplementedError(
            "only signature generation is available in pure Python"
        )
    target = args[args.index("-h") + 1]
    module = args[args.index("-m") + 1] if "-m" in args else "untitled"
    routines = []
    for path in args:
        if not path.lower().endswith((".f", ".for", ".f90", ".f95", ".f03", ".f08")):
            continue
        source = Path(path).read_text()
        for m in re.finditer(
            r"^\s*subroutine\s+(\w+)\s*\(([^)]*)\)(.*?)^\s*end(?:\s+subroutine)?\b",
            source,
            re.I | re.S | re.M,
        ):
            name, arguments, body = m.groups()
            declarations = [
                line.strip()
                for line in body.splitlines()
                if re.match(
                    r"\s*(double precision|real|integer|complex|logical|character)\b",
                    line,
                    re.I,
                )
            ]
            routines.extend(
                [
                    f"subroutine {name}({arguments})",
                    *declarations,
                    f"end subroutine {name}",
                ]
            )
    if not routines:
        raise ValueError("no subroutine declarations found")
    content = "\n".join(
        [
            f"python module {module}",
            "interface",
            *routines,
            "end interface",
            f"end python module {module}",
            "",
        ]
    )
    if target == "stdout":
        print(content, end="")
    else:
        with open(target, "w" if "--overwrite-signature" in args else "x") as f:
            f.write(content)
    return {}
