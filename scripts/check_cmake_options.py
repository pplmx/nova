#!/usr/bin/env python3
"""Check that every CMake option this project declares is read by something.

An option nothing reads is a promise the build does not keep: NOVA_ENABLE_NVBLOX
defaulted ON and described itself as enabling profiling integration, while no CMakeLists
read the variable and nvblox_metrics.cpp compiled unconditionally. A reader who set it
saw the build succeed and got nothing.

Static analysis cannot tell whether an option's *effect* is meaningful, but it can tell
whether the variable is referenced at all, which is the cheaper half and the half that
was wrong. A name counts as read when it appears outside its own option() line and
outside a comment.

KNOWN_UNREAD lists the options that are currently unread on purpose, with the reason.
Anything else that stops being read fails this check, so a new no-op option is reported
when it is added rather than after someone relies on it.

Usage:
    python3 scripts/check_cmake_options.py

Exits 1 naming every option that is declared and never read.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# Options that nothing reads, with why that is currently accepted. Keep this list short:
# an addition here is a decision, not a formality.
KNOWN_UNREAD = {
    "NOVA_ENABLE_NVBLOX": "declared for a planned Nsight Compute integration; no reader yet "
    "(nvblox_metrics.cpp compiles unconditionally). Documented as such in CMakeLists.txt.",
}


def option_declarations() -> dict[str, Path]:
    """Every option(NAME ...) this project declares, with the file that declares it."""
    found: dict[str, Path] = {}
    sources = [REPO / "CMakeLists.txt"]
    sources += [REPO / "src/CMakeLists.txt", REPO / "tests/CMakeLists.txt"]
    sources += [REPO / "benchmark/CMakeLists.txt", REPO / "examples/CMakeLists.txt"]
    sources += sorted(REPO.glob("cmake/*.cmake"))
    sources += sorted(REPO.glob("tests/*.txt"))  # CMakeFuzz.txt and friends
    for path in sources:
        if not path.is_file():
            continue
        for m in re.finditer(r"^\s*option\((\w+)", path.read_text(encoding="utf-8", errors="ignore"), re.M):
            found.setdefault(m.group(1), path)
    return found


def readers(name: str) -> int:
    """How many non-comment lines mention the name outside its own declaration."""
    count = 0
    for path in [REPO / "CMakeLists.txt", *sorted(REPO.glob("cmake/*.cmake")),
                 *sorted(REPO.glob("src/**/CMakeLists.txt")), *sorted(REPO.glob("tests/*.txt")),
                 REPO / "tests/CMakeLists.txt", REPO / "benchmark/CMakeLists.txt",
                 REPO / "examples/CMakeLists.txt"]:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            stripped = line.strip()
            if stripped.startswith("#") or f"option({name}" in line:
                continue
            if name in line:
                count += 1
    return count


def main() -> int:
    declarations = option_declarations()
    unread = sorted(name for name in declarations if readers(name) == 0)
    unexpected = [name for name in unread if name not in KNOWN_UNREAD]

    for name in unread:
        where = declarations[name].relative_to(REPO)
        if name in KNOWN_UNREAD:
            print(f"known unread: {name} ({where}) -- {KNOWN_UNREAD[name]}")
        else:
            print(f"UNREAD OPTION: {name} ({where}) -- declared and never referenced", file=sys.stderr)

    if unexpected:
        print("", file=sys.stderr)
        print(f"{len(unexpected)} option(s) are declared and never read. Either wire them up, remove them,", file=sys.stderr)
        print("or add them to KNOWN_UNREAD with the reason they are inert.", file=sys.stderr)
        return 1

    print(f"CMake options: {len(declarations)} declared, {len(unread)} known unread, 0 unexpected")
    return 0


if __name__ == "__main__":
    sys.exit(main())
