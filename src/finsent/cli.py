"""Command-line entry point (stages are added as the pipeline grows)."""

from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="finsent", description=__doc__)
    p.parse_args(argv)


if __name__ == "__main__":
    main()
