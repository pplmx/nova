#!/usr/bin/env python3
"""Check that the names in documentation's ```cmake blocks exist in the build.

check_doc_examples.py compiles ```cpp blocks and skips everything else, so a ```cmake
block was never read by any gate. docs/PERFORMANCE_TOOLING.md showed
`target_link_libraries(your_target PRIVATE cuda_impl)` -- an installed package exports
under the namespace its install(EXPORT ...) names, so the linkable target is
Nova::cuda_impl and the bare name fails at configure time -- and nothing reported it
for as long as the page existed.

This checks two things in every ```cmake block under docs/ and in README.md:

  - a target_link_libraries() target resolves to either an install()ed target with the
    Nova:: namespace, or a target this build defines;
  - a NOVA_* name is a CMake option, or a macro the sources define (NOVA_CHECK and
    NOVA_TIMELINE_* are macros, not options).

Names that are placeholders (your_target, app) are the caller's to define, so only the
library side of the link line is checked.

Usage:
    python3 scripts/check_doc_cmake.py

Exits 1 naming every unresolvable reference.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CMAKE_FILES = [
    REPO / "CMakeLists.txt",
    REPO / "src/CMakeLists.txt",
    REPO / "tests/CMakeLists.txt",
    REPO / "benchmark/CMakeLists.txt",
    REPO / "examples/CMakeLists.txt",
]
BLOCK = re.compile(r"```cmake\n(.*?)```", re.S)
LINK = re.compile(r"target_link_libraries\(\s*\w+\s+(?:PRIVATE|PUBLIC|INTERFACE)\s+([\w:]+)")
NOVA_NAME = re.compile(r"\b(NOVA_[A-Z0-9_]+)\b")


def build_facts() -> tuple[set[str], set[str], set[str]]:
    text = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in CMAKE_FILES if p.exists())
    cmake_dir = REPO / "cmake"
    if cmake_dir.is_dir():
        text += "\n" + "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in cmake_dir.glob("*.cmake"))

    defined = set(re.findall(r"add_(?:executable|library)\(\s*([\w:-]+)", text))
    options = set(re.findall(r"option\((\w+)", text))
    installed: set[str] = set()
    for m in re.finditer(r"install\(TARGETS\s+([\w\s]+?)\)", text, re.S):
        installed.update(m.group(1).split())

    # Macros the headers define; a NOVA_* name in a doc may be one of these rather than an option.
    for header in (REPO / "include").rglob("*"):
        if header.suffix in {".h", ".hpp"}:
            for m in re.finditer(r"#define\s+(NOVA_[A-Z0-9_]+)", header.read_text(encoding="utf-8", errors="ignore")):
                defined.add(m.group(1))
    return defined, options, installed


def main() -> int:
    defined, options, installed = build_facts()
    issues: list[str] = []
    checked = 0

    pages = sorted(REPO.glob("docs/*.md")) + [REPO / "README.md"]
    for page in pages:
        for block in BLOCK.findall(page.read_text(encoding="utf-8", errors="ignore")):
            for target in LINK.findall(block):
                checked += 1
                namespace, _, name = target.partition("::")
                if namespace == "Nova":
                    if name not in installed:
                        issues.append(f"{page.relative_to(REPO)}: {target} -- not an install()ed target")
                elif namespace:
                    issues.append(f"{page.relative_to(REPO)}: {target} -- unexpected namespace, install(EXPORT) uses Nova::")
                elif name not in defined:
                    issues.append(f"{page.relative_to(REPO)}: {target} -- no such build target")
            for name in NOVA_NAME.findall(block):
                checked += 1
                if name not in options and name not in defined:
                    issues.append(f"{page.relative_to(REPO)}: {name} -- not a CMake option or a defined macro")

    if issues:
        print(f"Unresolvable names in cmake blocks: {len(issues)} of {checked} checked", file=sys.stderr)
        for entry in issues:
            print(f"  {entry}", file=sys.stderr)
        return 1

    print(f"Doc cmake blocks resolve: {checked} names checked across {len(pages)} pages")
    return 0


if __name__ == "__main__":
    sys.exit(main())
