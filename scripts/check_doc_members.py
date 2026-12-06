#!/usr/bin/env python3
"""Check that documentation fragments only call members the classes actually have.

scripts/check_tutorial_snippets.py compiles the blocks that form a complete
translation unit, which is the strongest check available -- but most blocks in
docs/ are fragments: a call, a declaration, a config snippet. Those cannot be
compiled without inventing surrounding code, so that gate skips them, and an API
error inside one goes unseen.

Two such errors had shipped:

    docs/tutorials/01-quick-start.md     Buffer::host_data / device_data / sync_to_*
                                         (none of the four exist)
    docs/tutorials/03-checkpoint.md      CheckpointManager::save / load
                                         (the real names are save_checkpoint /
                                          load_checkpoint)
    docs/tutorials/02-multi-gpu.md       Buffer::device_data
                                         (Buffer::data() is the device pointer)

Each was a class the snippet declared by its real, fully-qualified name and then
called a method on that did not exist. That is checkable without a compiler: read
the class's declared member names out of the headers, then compare.

Deliberately conservative. It reports only when

  * a variable is declared with a fully-qualified library type (`cuda::...::X`),
    so the type is unambiguous,
  * that class is defined in include/, and
  * the called name appears nowhere among that class's declared members.

Unknown classes, unqualified types, and anything that looks like free-function
use are left alone -- a false positive here would force someone to work around
the check rather than fix the page.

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
# `auto& manager = nova::checkpoint::CheckpointManager::instance();` and
# `auto backend = nova::checkpoint::FileStorageBackend(...)` both bind a variable to a
# qualified library class without naming its type, which the declaration pattern above
# cannot see. The checkpoint page uses the first form for every call it makes.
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
        if "superpowers" in page.parts:
            continue
        try:
            text = page.read_text(errors="replace")
        except OSError:
            continue
        blocks = BLOCK.findall(text)

        # A binding and the calls that use it are often in DIFFERENT blocks: the
        # checkpoint page declares `auto& manager = CheckpointManager::instance()`
        # in its first block and calls manager.save_checkpoint() in the next.
        # Scanning each block alone misses that, which is why the first version of
        # this check called the page clean while it documented a manager.save()
        # that does not exist. Bindings are collected per PAGE, applied to every
        # block on it.
        page_bindings: list[tuple[str, str]] = []
        for code in blocks:
            page_bindings += [(d.group(1), d.group(2)) for d in VAR_DECL.finditer(code)]
            # AUTO_BIND captures (variable, qualified type); VAR_DECL captures
            # (qualified type, variable). The tuples are normalised to (type, variable)
            # here -- reading them straight out, the two orders disagreed and every
            # auto-bound variable silently resolved to a class called `manager`,
            # which is why the cross-block test above found nothing.
            page_bindings += [(b.group(2), b.group(1)) for b in AUTO_BIND.finditer(code)]

        for index, code in enumerate(blocks):
            for qualified, var in page_bindings:
                # Take the last segment that names a known class, not the last one
                # outright: `auto& x = X::instance()` yields
                # "...::CheckpointManager::instance", whose final segment is the
                # METHOD name. Reading [-1] classified the variable as belonging to
                # a class called `instance`, which no header defines, so the scan
                # skipped it and reported the page clean.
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
