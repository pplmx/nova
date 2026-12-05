#!/usr/bin/env python3
"""Check that the links between documentation pages resolve.

Two kinds of link live in docs/ and README.md: a path to another file, and a path with an
anchor (#section-heading). Nothing checked either. Round 68 found include-order.md pointing
at `build-performance.md#the-ci-preset-currently-fails-to-build`, a section that had been
deleted; both existing doc gates stayed green, because check_readme_includes.py resolves
`#include` directives and check_doc_examples.py compiles code blocks, and neither looks at
links between pages.

External links (http, mailto) are not fetched -- this is a structural check, not a
reachability one, and a CI job should not depend on the network.

Usage:
    python3 scripts/check_doc_links.py

Exits 1 and names every broken link when any is found.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# [label](target) where target has no scheme
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")


def slug(heading: str) -> str:
    """GitHub's anchor form for a heading: lowercase, spaces to hyphens, punctuation dropped."""
    text = heading.strip().lower()
    text = re.sub(r"[^\w\s-]", "", text)
    return re.sub(r"\s+", "-", text)


def anchors_of(path: Path) -> set[str]:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return set()
    found = set()
    for line in text.splitlines():
        m = re.match(r"^#{1,6}\s+(.*)$", line)
        if m:
            found.add(slug(m.group(1)))
    return found


def main() -> int:
    pages = sorted(REPO.glob("docs/*.md")) + [REPO / "README.md"]
    cache: dict[Path, set[str]] = {}
    broken = []
    checked = 0

    for page in pages:
        text = page.read_text(encoding="utf-8", errors="ignore")
        for m in LINK.finditer(text):
            target = m.group(1)
            if SCHEME.match(target) or target.startswith("#"):
                continue
            checked += 1
            path_part, _, anchor = target.partition("#")
            destination = (page.parent / path_part).resolve() if path_part else page
            if not destination.exists():
                broken.append(f"{page.relative_to(REPO)}: {target} -- no such file")
                continue
            if anchor:
                if destination not in cache:
                    cache[destination] = anchors_of(destination)
                if anchor not in cache[destination]:
                    broken.append(f"{page.relative_to(REPO)}: {target} -- no heading with that anchor")

    if broken:
        print(f"Broken links: {len(broken)} of {checked} checked", file=sys.stderr)
        for entry in broken:
            print(f"  {entry}", file=sys.stderr)
        return 1

    print(f"Doc links resolve: {checked} checked across {len(pages)} pages")
    return 0


if __name__ == "__main__":
    sys.exit(main())
