#!/usr/bin/env python
"""Regenerate the standalone graphical abstract from the one embedded in the article.

Elsevier takes the graphical abstract as a separate upload, so there are two
copies of the same picture and nothing keeps them equal. Nothing did: the
standalone file still advertised "Six CPU sentinels" after the article had split
five treatment-delivery gates from one evaluation-integrity gate, and the two
would have been submitted together.

    python make_graphical_abstract.py            # write the standalone .tex
    python make_graphical_abstract.py --check    # non-zero if it has drifted
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
TEX = PAPER / "elsarticle" / "articulo.tex"
OUT = PAPER / "elsarticle" / "graphical_abstract.tex"

PREAMBLE = r"""% GENERATED from the graphicalabstract block of articulo.tex.
% Do not edit by hand: run scripts/make_graphical_abstract.py, so the separate
% Elsevier upload and the embedded version cannot drift apart.
\documentclass[border=8pt]{standalone}
\usepackage[T1]{fontenc}
\renewcommand{\sfdefault}{lmss}
\renewcommand{\ttdefault}{lmtt}
\usepackage{times}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,calc}

\begin{document}
"""


def build() -> str:
    art = TEX.read_text()
    match = re.search(r"\\begin\{graphicalabstract\}(.*?)\\end\{graphicalabstract\}",
                      art, re.S)
    if not match:
        raise SystemExit("no graphicalabstract block in articulo.tex")
    body = match.group(1).replace("\\centering\n", "").strip()
    # The article scales the picture to the text width; standalone crops to the
    # drawing instead, so the wrapper comes off.
    body = re.sub(r"^\\resizebox\{\\linewidth\}\{!\}\{%\s*", "", body)
    body = re.sub(r"\}\s*$", "", body).strip()
    return PREAMBLE + body + "\n\\end{document}\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    tex = build()
    if args.check:
        current = OUT.read_text() if OUT.exists() else ""
        if current.strip() != tex.strip():
            print(f"STALE: {OUT.name} has drifted from the article's version",
                  file=sys.stderr)
            return 1
        print(f"{OUT.name} matches the embedded graphical abstract")
        return 0

    OUT.write_text(tex)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
