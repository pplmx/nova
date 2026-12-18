#!/usr/bin/env python3
"""Check that documentation fragments only call members the classes actually have.

Reports only when a variable has a fully-qualified library type defined in include/ and the
called name is absent from that class's declared members.

Usage:
    python3 scripts/check_doc_members.py [--root DIR]

Exits 1 listing every mismatch, so CI can fail on it.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

BLOCK = re.compile(r"```cpp\n(.*?)```", re.S)
CLASS_DECL = re.compile(r"class\s+(\w+)\s*[:{]")
MEMBER = re.compile(r"\b(\w+)\s*\(")
VAR_DECL = re.compile(r"([A-Za-z_]\w*(?:::\w+)+)\s*(?:<[^>]*>)?\s+(\w+)\s*[\(;,]")
# Bind variables to qualified library classes without a written type.
AUTO_BIND = re.compile(r"\bauto\s*&?\s*(\w+)\s*=\s*([A-Za-z_]\w*(?:::\w+)+)")

# Names every C++ container-ish type answers that are not declared members of one class.
ALLOWED = {
    "begin",
    "end",
    "size",
    "empty",
    "count",
    "data",
    "cbegin",
    "cend",
    "operator",
}


def collect_members(include_root: pathlib.Path) -> dict[str, set[str]]:
    """Map each class name to the set of identifiers called anywhere in its body."""
    members: dict[str, set[str]] = {}
    for header in include_root.rglob("*.h*"):
        try:
            text = header.read_text(errors="replace")
        except OSError:
            continue
        for match in CLASS_DECL.finditer(text):
            name = match.group(1)
            start = match.end()
            # A crude body: up to the next class in the same file, or a bounded window.
            nxt = text.find("\n    class ", start)
            body = text[start : nxt if nxt != -1 else start + 6000]
            members.setdefault(name, set()).update(MEMBER.findall(body))
    return members


def scan(docs_root: pathlib.Path, members: dict[str, set[str]]) -> list[str]:
    problems: list[str] = []
    for page in sorted(docs_root.rglob("*.md")):
        try:
            text = page.read_text(errors="replace")
        except OSError:
            continue
        blocks = BLOCK.findall(text)

        # Bindings and calls may be in different blocks; collect bindings per page.
        page_bindings: list[tuple[str, str]] = []
        for code in blocks:
            page_bindings += [(d.group(1), d.group(2)) for d in VAR_DECL.finditer(code)]
            # Normalise both capture patterns to (type, variable).
            page_bindings += [(b.group(2), b.group(1)) for b in AUTO_BIND.finditer(code)]

        for index, code in enumerate(blocks):
            for qualified, var in page_bindings:
                # Use the last segment naming a known class; the final segment is
                # typically a method like instance().
                cls = next((seg for seg in reversed(qualified.split("::")) if seg in members), None)
                if cls is None:
                    continue
                call = re.compile(r"\b" + re.escape(var) + r"\.(\w+)\s*\(")
                for found in call.finditer(code):
                    method = found.group(1)
                    if method in ALLOWED or method in members[cls]:
                        continue
                    problems.append(f"{page}: block {index}: {var}.{method}() -- {cls} has no member '{method}'")
    return problems


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=".", help="repository root (default: current directory)")
    args = parser.parse_args(argv)

    root = pathlib.Path(args.root).resolve()
    include_root = root / "include"
    docs_root = root / "docs"
    for needed in (include_root, docs_root):
        if not needed.is_dir():
            print(f"error: {needed} not found", file=sys.stderr)
            return 2

    members = collect_members(include_root)
    problems = scan(docs_root, members)
    if problems:
        print("Documentation calls members that the classes do not have:\n", file=sys.stderr)
        for line in problems:
            print(f"  {line}", file=sys.stderr)
        return 1

    print(f"Doc member references resolve: {len(members)} classes known, 0 mismatches")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
