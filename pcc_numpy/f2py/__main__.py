"""Command-line entry point for the Python signature generator."""

import sys
from .. import __version__
from . import run_main


def main():
    args = sys.argv[1:]
    if args in (["-v"], ["--version"]):
        print(__version__)
    else:
        run_main(args)


if __name__ == "__main__":
    main()
