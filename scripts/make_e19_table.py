#!/usr/bin/env python
"""Turn the E19 evaluator's frozen output into the manuscript's table and macros.

Every figure the article states about E19 --- the per-seed cells, the column
header, the aggregates, and the name of the seed carrying the largest primary
difference --- is emitted here from the evaluator's CSV, so that the prose quotes
macros instead of restating numbers. The multi-seed campaign taught us why: when
that matrix grew from 21 to 27 cells the table updated and the abstract did not.

    python make_e19_table.py            # print the LaTeX body and the macros
    python make_e19_table.py --write    # write elsarticle/generated_e19.tex
    python make_e19_table.py --check    # stale or semantically wrong -> non-zero

--check does two things, and the second exists because the first was not enough.
It compares the generated file against what this script would emit now, and then
re-parses that file and verifies every printed cell against the CSV under the
label its own header carries. A generator agreeing with its own output is not
evidence: an earlier version ordered columns with sorted() over seeds read as
strings, giving 2021, 424242, 7, while the manuscript typed the header as
2021, 7, 424242. Two columns carried each other's seed for a full revision, and
the staleness check reported the file as current throughout.

Until the evaluation lands, --write emits macros that say so, so that a partial
draft renders "not yet measured" rather than a blank or a stale figure.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import statistics
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
PROJECT = PAPER.parent

#: Where the evaluator's frozen output lives, tried in order.
#:
#: The strict run is authoritative: it verifies the digest of the weights each
#: arm actually loaded, not only that a checkpoint of the right name existed.
#: Its twelve paired deltas are bit-identical to the preliminary run kept at
#: e19_prefix_vs_window_preliminary_20260727.
#:
#: This used to be one hard-coded absolute path under a home directory, which
#: made the script unrunnable for anyone who obtained it from the deposit --- in
#: an article arguing that released code should do what it says. The released
#: copy finds the CSVs beside itself; ``--result-dir`` overrides both.
RESULT_CANDIDATES = (
    PROJECT / "metricas" / "fair_eval" / "e19_prefix_vs_window_strict_v1",
    PAPER / "data" / "e19",
    Path(__file__).resolve().parent.parent / "data" / "e19",
)
PAIRED_NAME = "e19_paired_deltas_by_seed.csv"
SUMMARY_NAME = "e19_descriptive_summary.csv"


def _default_results() -> Path:
    for candidate in RESULT_CANDIDATES:
        if (candidate / PAIRED_NAME).is_file():
            return candidate
    return RESULT_CANDIDATES[0]


RESULTS = _default_results()
PAIRED = RESULTS / PAIRED_NAME
SUMMARY = RESULTS / SUMMARY_NAME
OUT = PAPER / "elsarticle" / "generated_e19.tex"
METRICS = ("PSNR", "SSIM", "LPIPS", "DISTS")
DEC = {"PSNR": 3, "SSIM": 4, "LPIPS": 4, "DISTS": 4}
# Endpoint used by the retrospective descriptive closeout. The release contains
# no dated artefact establishing this choice before the first reported run.
PRIMARY = "LPIPS"

#: The seed order, declared once and used for both the values and the header.
#:
#: This constant exists because of a real defect. An earlier version took the
#: column order from ``sorted(seeds)`` while the manuscript wrote the header by
#: hand. The seeds are read from CSV as strings, so ``sorted`` gave
#: ``2021, 424242, 7`` while the header said ``2021, 7, 424242``: columns two
#: and three were labelled with each other's seed for every metric. The
#: aggregates were unaffected --- a mean does not care about column order ---
#: which is precisely why it survived several readings. Anything that prints a
#: per-seed value must take its order from here, and ``--check`` refuses to pass
#: if the set of seeds in the data is not exactly this one.
SEED_ORDER = ("2021", "7", "424242")


def available() -> bool:
    return PAIRED.exists() and SUMMARY.exists()


def load() -> tuple[dict, dict, str]:
    """(paired deltas by metric/seed, summary by metric, source digest)."""
    paired: dict[str, dict[str, float]] = {}
    with open(PAIRED) as fh:
        for r in csv.DictReader(fh):
            paired.setdefault(r["metric"], {})[r["seed"]] = float(
                r["delta_window_minus_legacy"])
    summary: dict[str, dict[str, str]] = {}
    with open(SUMMARY) as fh:
        for r in csv.DictReader(fh):
            summary[r["metric"]] = r
    h = hashlib.sha256(PAIRED.read_bytes() + SUMMARY.read_bytes()).hexdigest()
    return paired, summary, h


def describe(deltas: dict[str, float], better: str) -> dict:
    """Describe the paired differences. No rule, no verdict, no threshold.

    An earlier version of this file implemented a binary resolved/unresolved
    decision and incorrectly attributed prior standing to it. That rule was
    written after the six runs finished and has been removed. The retrospective
    analysis plan treats the E18 range as context, not a decision threshold, and
    does not turn the pattern into a binary effect/no-effect call. What remains
    is what three paired runs can support: the sign of each difference, how many
    agree, and the spread.
    """
    vals = list(deltas.values())
    if not vals:
        return {}
    # "Favours correct_window" means the delta points the way the metric improves:
    # up for PSNR and SSIM, down for LPIPS and DISTS.
    favours = sum(1 for v in vals if (v > 0) == (better == "higher"))
    return {
        "n": len(vals),
        "favours_window": favours,
        "mean": statistics.fmean(vals),
        "median": statistics.median(vals),
        "sd": statistics.stdev(vals) if len(vals) > 1 else float("nan"),
        "min": min(vals), "max": max(vals),
    }


def build_tex() -> str:
    if not available():
        return (
            "% GENERATED by scripts/make_e19_table.py --- evaluation not yet complete.\n"
            "\\newif\\ifeNineReady\\eNineReadyfalse\n"
            "\\newcommand{\\eNineStatus}{not yet measured}\n"
            "\\newcommand{\\eNineSeeds}{0}\n"
            "\\newcommand{\\eNineAgree}{--}\n"
            + "".join(f"\\newcommand{{\\eNineDelta{m}}}{{--}}\n"
                      f"\\newcommand{{\\eNineMedian{m}}}{{--}}\n"
                      f"\\newcommand{{\\eNineRange{m}}}{{--}}\n"
                      f"\\newcommand{{\\eNineSD{m}}}{{--}}\n" for m in METRICS)
            + "\\newcommand{\\eNineBody}{\\emph{Awaiting evaluation.}}\n")

    paired, summary, digest = load()
    found = {s for d in paired.values() for s in d}
    if found != set(SEED_ORDER):
        raise SystemExit(
            f"seed set mismatch: data has {sorted(found)}, SEED_ORDER declares "
            f"{list(SEED_ORDER)}. Refusing to emit a table whose columns cannot "
            f"be labelled from a declared order.")
    seeds = list(SEED_ORDER)
    better = {m: summary[m]["better_direction"] for m in METRICS if m in summary}

    L = ["% GENERATED by scripts/make_e19_table.py --- do not edit by hand.",
         f"% source: {PAIRED.name} + {SUMMARY.name}  sha256 {digest}",
         # A switch, not a string comparison: the results subsection is read in or
         # out of the document depending on whether the evaluation has landed.
         r"\newif\ifeNineReady\eNineReadytrue",
         r"\newcommand{\eNineStatus}{measured}",
         rf"\newcommand{{\eNineSeeds}}{{{len(seeds)}}}"]

    prim = describe(paired.get(PRIMARY, {}), better.get(PRIMARY, "lower"))
    L.append(rf"\newcommand{{\eNineAgree}}{{{prim.get('favours_window', 0)}}}")

    # The header is emitted here, from the same constant as the values. It used
    # to be typed into the manuscript, which is how the labels and the columns
    # came apart without either file looking wrong on its own.
    L.append(r"\newcommand{\eNineHeader}{" + " & ".join(seeds) + "}")

    # Name the seed carrying the largest primary-metric difference, so the prose
    # can quote it instead of restating it. The earlier mismatch put the wrong
    # seed in that sentence for a full revision cycle.
    dprim = paired.get(PRIMARY, {})
    if dprim:
        dom = max(dprim, key=lambda s: abs(dprim[s]))
        share = abs(dprim[dom]) / sum(abs(v) for v in dprim.values())
        L.append(rf"\newcommand{{\eNineDominantSeed}}{{{dom}}}")
        L.append(rf"\newcommand{{\eNineDominantShare}}{{{share*100:.0f}}}")

    rows = []
    for m in METRICS:
        d, dec = paired.get(m, {}), DEC[m]
        st = describe(d, better.get(m, "lower"))
        L.append(rf"\newcommand{{\eNineDelta{m}}}{{{st['mean']:+.{dec}f}}}")
        L.append(rf"\newcommand{{\eNineMedian{m}}}{{{st['median']:+.{dec}f}}}")
        L.append(rf"\newcommand{{\eNineSD{m}}}{{{st['sd']:.{dec}f}}}")
        # The closeout lists mean, median, range and SD as the descriptive
        # summary it owes. Range was reconstructible from the three printed
        # cells but never printed, so it is emitted as a column of its own
        # rather than left to the reader's arithmetic.
        L.append(rf"\newcommand{{\eNineRange{m}}}{{{st['min']:+.{dec}f} to "
                 rf"{st['max']:+.{dec}f}}}")
        per = " & ".join(f"{d[s]:+.{dec}f}" for s in seeds)
        # Report how many pairs favour correct_window, and nothing more: with three
        # run-level pairs there is no basis for a significance, equivalence or
        # bound claim, and the retrospective descriptive plan does not convert
        # the pattern into a binary decision.
        # The range is emitted as \eNineRangeM rather than as a ninth column:
        # the table already runs to the width of one column, and the closeout's
        # requirement is that the figure be printed and generated, not that it
        # sit in the grid. The prose quotes the macro.
        rows.append(f"{m} ({'higher' if better.get(m)=='higher' else 'lower'} better) & {per} & "
                    f"{st['mean']:+.{dec}f} & {st['median']:+.{dec}f} & {st['sd']:.{dec}f} & "
                    f"{st['favours_window']} of {st['n']} \\\\")
    L.append(r"\newcommand{\eNineBody}{%")
    L.extend(rows)
    L.append("}")
    return "\n".join(L) + "\n"


def verify_semantics(tex: str) -> bool:
    """Read the emitted table back and check every cell against the source CSV.

    Deliberately independent of ``build_tex``: it parses the LaTeX it is given,
    takes the seed labels from the emitted header rather than from
    ``SEED_ORDER``, and looks each value up in the CSV. A generator that agrees
    with itself cannot pass this by construction --- which is the failure mode
    that let a column swap survive.
    """
    import re

    header = re.search(r"\\newcommand\{\\eNineHeader\}\{([^{}]*)\}", tex)
    body = re.search(r"\\newcommand\{\\eNineBody\}\{%\n(.*?)\n\}", tex, re.S)
    if not header or not body:
        print("SEMANTIC: no header or body to verify", file=sys.stderr)
        return False

    labels = [s.strip() for s in header.group(1).split("&")]
    paired, _, _ = load()
    ok = True
    for line in body.group(1).splitlines():
        cells = [c.strip() for c in line.replace(r"\\", "").split("&")]
        metric = cells[0].split()[0]
        for label, printed in zip(labels, cells[1:1 + len(labels)]):
            expected = paired.get(metric, {}).get(label)
            if expected is None:
                print(f"SEMANTIC: {metric} has no value for seed {label}", file=sys.stderr)
                ok = False
                continue
            if abs(float(printed) - expected) > 10 ** -DEC[metric] / 2:
                print(f"SEMANTIC: {metric} column '{label}' prints {printed} "
                      f"but the CSV holds {expected:+.6f}", file=sys.stderr)
                ok = False
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--result-dir", type=Path, default=None,
                    help="directory holding the evaluator's two frozen CSVs "
                         f"({PAIRED_NAME}, {SUMMARY_NAME}); defaults to the "
                         "first of the known locations that exists")
    args = ap.parse_args()

    if args.result_dir is not None:
        globals()["RESULTS"] = args.result_dir
        globals()["PAIRED"] = args.result_dir / PAIRED_NAME
        globals()["SUMMARY"] = args.result_dir / SUMMARY_NAME

    tex = build_tex()
    if args.check:
        current = OUT.read_text() if OUT.exists() else ""
        # the comment line carries the digest, so a stale file differs here first
        if current.strip() != tex.strip():
            print(f"STALE: {OUT} does not match the evaluator output", file=sys.stderr)
            return 1
        # Freshness is not correctness. The swapped-column defect passed this
        # check every time, because the generator agreed with the file it had
        # generated. What follows compares the printed cells against the CSV,
        # column by column, under the labels the header actually carries.
        if not verify_semantics(tex):
            return 1
        print(f"{OUT.name} is current, and its columns match their labels")
        return 0

    print(tex)
    if args.write:
        OUT.write_text(tex)
        print(f"wrote {OUT}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
