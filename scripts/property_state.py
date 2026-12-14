#!/usr/bin/env python3
"""Print the derived property state and reject a stale property binary.

The counts live in the manifest, the property registry and ctest; docs link to
this script instead of repeating them. The stale check catches the failure mode
where the manifest lists a property that the already-built property_fixes binary
does not contain: the binary then fails at startup with "unknown property".
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MANIFEST = REPO / "tests/property/fix_manifest.tsv"
SOURCE = REPO / "tests/property/fix_properties.cpp"
PROPERTY_ID = re.compile(r"PROP-[A-Z0-9-]+")


def registered_properties() -> set[str]:
    return set(PROPERTY_ID.findall(SOURCE.read_text(encoding="utf-8")))


def manifest_mapping() -> tuple[set[str], int, int]:
    lines = MANIFEST.read_text(encoding="utf-8").splitlines()
    rows = [line.split("\t") for line in lines[1:] if line.strip()]
    mapped: set[str] = set()
    mapped_rows = 0
    for row in rows:
        if len(row) >= 8 and row[7].strip():
            mapped_rows += 1
            mapped.update(PROPERTY_ID.findall(row[7]))
    return mapped, mapped_rows, len(rows)


def ctest_total(build_dir: Path) -> int | None:
    result = subprocess.run(
        ["ctest", "-N"],
        cwd=build_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    match = re.search(r"Total Tests:\s*(\d+)", result.stdout)
    return int(match.group(1)) if match else None


def main(argv: list[str]) -> int:
    build_dir = Path(argv[1]) if len(argv) > 1 else REPO / "build-ninja"
    ids = registered_properties()
    mapped, mapped_count, total = manifest_mapping()
    unknown = sorted(mapped - ids)

    print(f"properties registered: {len(ids)}")
    print(
        f"manifest mapped:       {mapped_count}/{total} fix commits ({len(mapped)} distinct properties)"
    )
    print(f"manifest IDs missing from the registry: {len(unknown)}")
    for prop in unknown:
        print(f"  missing: {prop}")

    binary = build_dir / "bin/property_fixes"
    if not binary.is_file():
        print(f"binary:                not built ({binary})")
    else:
        newest_input = max(SOURCE.stat().st_mtime, MANIFEST.stat().st_mtime)
        if binary.stat().st_mtime < newest_input:
            print(f"binary:                STALE ({binary} is older than its sources)")
            return 1
        print(f"binary:                up to date ({binary})")

    tests = ctest_total(build_dir)
    print(
        f"ctest tests:           {tests if tests is not None else 'unavailable'} ({build_dir.name})"
    )
    return 1 if unknown else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
