#!/usr/bin/env python
"""Check the highlights against Elsevier's limits before the file is submitted.

Three to five items, at most 85 characters each including spaces, no acronyms.
The count is done on what a reader sees, so LaTeX macros are expanded from
``generated_numbers.tex`` first --- counting ``\\nfSignKept{}`` as ten characters
is how a highlight passes here and is rejected at the journal.

    python check_highlights.py          # report
    python check_highlights.py --strict # exit non-zero on any violation
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
TEX = PAPER / "elsarticle" / "articulo.tex"
GENERATED = PAPER / "elsarticle" / "generated_numbers.tex"
LIMIT = 85
MIN_ITEMS, MAX_ITEMS = 3, 5
# Acronyms Elsevier asks authors to avoid in highlights. Extend as needed.
ACRONYMS = re.compile(r"\b(RNG|GPU|CPU|LPIPS|DISTS|PSNR|SSIM|JSON|API|YAML)\b")


def macros() -> dict[str, str]:
    """Map ``\\name{}`` to its rendered value, from the generated macro file."""
    out: dict[str, str] = {}
    if GENERATED.exists():
        for name, value in re.findall(r"\\newcommand\{\\(\w+)\}\{([^{}]*)\}",
                                      GENERATED.read_text()):
            out[name] = value
    return out


def rendered(item: str, subs: dict[str, str]) -> str:
    """Approximate what the reader sees, so the count means something."""
    s = item.strip()
    for name, value in subs.items():
        s = s.replace(f"\\{name}{{}}", value).replace(f"\\{name}", value)
    s = re.sub(r"\\emph\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\textbf\{([^{}]*)\}", r"\1", s)
    s = s.replace("---", "\u2014").replace("--", "\u2013")
    s = s.replace("\\%", "%").replace("\\&", "&").replace("~", " ")
    return re.sub(r"\s+", " ", s).strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()

    block = re.search(r"\\begin\{highlights\}(.*?)\\end\{highlights\}",
                      TEX.read_text(), re.S)
    if not block:
        print("no highlights block found", file=sys.stderr)
        return 2

    subs = macros()
    items = [rendered(i, subs) for i in re.findall(r"\\item\s+(.*)", block.group(1))]
    bad = 0

    if not MIN_ITEMS <= len(items) <= MAX_ITEMS:
        print(f"FAIL  {len(items)} highlights; Elsevier asks for "
              f"{MIN_ITEMS}--{MAX_ITEMS}")
        bad += 1

    for text in items:
        problems = []
        if len(text) > LIMIT:
            problems.append(f"{len(text) - LIMIT} over the {LIMIT}-character limit")
        found = set(ACRONYMS.findall(text))
        if found:
            problems.append("acronym: " + ", ".join(sorted(found)))
        mark = "FAIL" if problems else "ok  "
        bad += bool(problems)
        print(f"{mark} {len(text):3}  {text}")
        for p in problems:
            print(f"        -> {p}")

    # Elsevier takes the highlights as a separate upload, so the file and the
    # embedded block are two artefacts that can drift apart. They did: the file
    # still said "Six CPU sentinel gates" after the manuscript had split the
    # five delivery gates from the evaluation-integrity one.
    separate = TEX.parent / "highlights.txt"
    if separate.exists():
        lines = [l.strip() for l in separate.read_text().splitlines() if l.strip()]
        embedded = [re.sub(r"\s+", " ", i).replace("5--7", "5-7") for i in items]
        if [re.sub(r"\s+", " ", l) for l in lines] != embedded:
            print(f"\nFAIL  {separate.name} does not match the embedded block")
            for n, (a, b) in enumerate(zip(lines + [""] * 9, embedded + [""] * 9), 1):
                if a != b and (a or b):
                    print(f"        {n}. file    : {a or '(missing)'}")
                    print(f"           article : {b or '(missing)'}")
            bad += 1
        else:
            print(f"\nok    {separate.name} matches the embedded block")

    print(f"\n{len(items) - bad} of {len(items)} highlights are within the limits")
    return 1 if (bad and args.strict) else 0


if __name__ == "__main__":
    raise SystemExit(main())
