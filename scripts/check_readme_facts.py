#!/usr/bin/env python3
"""Keep the README from hard-coding a test count.

The registered-test count changes whenever a test is added, so embedding it in
README makes a second source of truth: it drifts, and keeping it in sync creates
count-only documentation commits. The README now tells readers to run `ctest -N`.

This script fails if a "N registered tests" figure is reintroduced, and otherwise
prints the live count so a reader can reproduce it.

Usage:
    python3 scripts/check_readme_facts.py [build-dir]
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
README = REPO / "README.md"
PATTERN = re.compile(r"\*\*(\d{2,})\s+registered tests\b")


def readme_count() -> int | None:
    match = PATTERN.search(README.read_text(encoding="utf-8"))
    return int(match.group(1)) if match is not None else None


def ctest_count(build_dir: Path) -> int:
    result = subprocess.run(
        ["ctest", "-N"],
        cwd=build_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        sys.exit(f"ctest -N failed in {build_dir}: {result.stderr.strip()}")

    match = re.search(r"Total Tests:\s*(\d+)", result.stdout)
    if match is None:
        sys.exit(f"could not find 'Total Tests:' in ctest -N output from {build_dir}")
    return int(match.group(1))


def main(argv: list[str]) -> int:
    build_dir = Path(argv[1]) if len(argv) > 1 else REPO / "build-ninja"
    if not build_dir.is_dir():
        sys.exit(f"build directory not found: {build_dir}")

    claimed = readme_count()
    if claimed is not None:
        print(
            f"README.md hard-codes {claimed} registered tests. Remove the figure and "
            "point readers at `ctest -N`; the count is derived, not a document fact.",
            file=sys.stderr,
        )
        return 1

    print(
        f"README has no hard-coded test count; ctest reports {ctest_count(build_dir)} registered tests."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
