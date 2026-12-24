"""Entrypoint for `python3 -m hermes_bench`."""

from __future__ import annotations

import sys

from hermes_bench.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
