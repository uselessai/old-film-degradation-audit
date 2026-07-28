#!/usr/bin/env python
"""Generate tab:noisefloor from the frozen matrix CSV, rather than by hand.

The table compares two ranges: how much a metric moves when only the ``seed``
field changes (within one matrix cell), and how much it moves between the
columns of the seed-2021 matrix. Both are computed here from the same files the
reproduction bundle ships, so the numbers in the manuscript cannot drift from
the data --- which is exactly how the first version of this table came to be
computed over six cells while nine were available.

    python make_noisefloor_table.py            # print the LaTeX body
    python make_noisefloor_table.py --write    # rewrite the block and generated macros
    python make_noisefloor_table.py --check    # fail if LaTeX and CSV are out of sync
    python make_noisefloor_table.py --json     # machine-readable, for the bundle
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
SEEDS_CSV = PAPER / "data" / "AL_matriz_semillas.csv"
MATRIX_CSV = PAPER / "data" / "AL_matriz_semillas.csv"
TEX = PAPER / "elsarticle" / "articulo.tex"
# The supplement is no longer a separate source: it was merged into
# articulo.tex (see elsarticle/FUENTES.md). The checker used to read it and
# died with FileNotFoundError, so "the table is covered by a reproducible
# check" stopped being true without anything reporting it.
SUPPLEMENT = None
METRICS = ("PSNR", "SSIM", "LPIPS", "DISTS")
EXPECTED_ARCHITECTURES = ("rrtn", "rtn", "mamba")
EXPECTED_COLUMNS = ("RRTN", "RTN", "MAMBA")
EXPECTED_SEEDS = ("2021", "7", "424242")
DECIMALS = {"PSNR": 3, "SSIM": 4, "LPIPS": 4, "DISTS": 4}
BASE_SEED = "2021"
TABLE_PATTERN = re.compile(
    r"(\\label\{tab:noisefloor\}.*?\\midrule\n)(.*?)(\\bottomrule)", re.S)


def load(path: Path) -> dict[tuple[str, str, str], dict[str, float]]:
    """(arch, regime, metric) -> {seed: value}."""
    out: dict[tuple[str, str, str], dict[str, float]] = defaultdict(dict)
    with open(path) as fh:
        for r in csv.DictReader(fh):
            key = (r["arch"], r["regime"], r["metric"])
            if r["seed"] in out[key]:
                raise ValueError(f"duplicate cell/seed/metric row: {key}, seed={r['seed']}")
            out[key][r["seed"]] = float(r["media"])
    return out


def seed_only_ranges(data) -> dict[str, tuple[float, int]]:
    """Mean within-cell range across seeds, over every cell with >= 2 seeds.

    Every completed cell enters. Restricting to a subset --- even unintentionally,
    by computing the table before the last architecture finished --- selects on
    the outcome.
    """
    res = {}
    for m in METRICS:
        rr = [max(v.values()) - min(v.values())
              for (a, g, mm), v in data.items() if mm == m and len(v) >= 2]
        res[m] = (statistics.mean(rr), len(rr)) if rr else (float("nan"), 0)
    return res


def column_ranges(data) -> dict[str, tuple[float, int]]:
    """Mean across-column range within a row of the base-seed matrix."""
    res = {}
    for m in METRICS:
        by_row: dict[str, list[float]] = defaultdict(list)
        for (a, g, mm), v in data.items():
            if mm == m and BASE_SEED in v:
                by_row[a].append(v[BASE_SEED])
        rr = [max(v) - min(v) for v in by_row.values() if len(v) >= 2]
        res[m] = (statistics.mean(rr), len(rr)) if rr else (float("nan"), 0)
    return res


def sign_conservation(data) -> dict[str, tuple[int, int]]:
    """How many column contrasts keep their sign across the seeds available.

    A contrast is one ordered pair of columns within one row, evaluated at the
    base seed and at every other seed for which both cells exist.
    """
    res = {}
    for m in METRICS:
        kept = total = 0
        rows = {a for (a, g, mm) in data if mm == m}
        for a in rows:
            cols = sorted({g for (aa, g, mm) in data if aa == a and mm == m})
            for i in range(len(cols)):
                for j in range(i + 1, len(cols)):
                    va = data.get((a, cols[i], m), {})
                    vb = data.get((a, cols[j], m), {})
                    shared = sorted(set(va) & set(vb) - {BASE_SEED})
                    if BASE_SEED not in va or BASE_SEED not in vb or not shared:
                        continue
                    base = va[BASE_SEED] - vb[BASE_SEED]
                    for s in shared:
                        total += 1
                        kept += int((va[s] - vb[s]) * base > 0)
        res[m] = (kept, total)
    return res


def sensitivity(data, cell=("mamba", "MAMBA"), seed=BASE_SEED) -> dict:
    """How much does one cell move the estimate, and in which direction?

    One cell of the campaign (`cell` at `seed`) was trained under a different
    framework version, so its seed-only range mixes seed with environment. The
    cheap and transparent answer to that is not to retrain it but to report what
    excluding it does: if the estimate moves against our own claim when the cell
    is dropped, then keeping it is the conservative choice and the confound
    cannot be what produces the result.
    """
    def floor(skip_cell=False, skip_seed=False):
        out = {}
        for m in METRICS:
            rr = []
            for (a, g, mm), v in data.items():
                if mm != m:
                    continue
                if skip_cell and (a, g) == cell:
                    continue
                vv = {k: x for k, x in v.items()
                      if not (skip_seed and (a, g) == cell and k == seed)}
                if len(vv) >= 2:
                    rr.append(max(vv.values()) - min(vv.values()))
            out[m] = statistics.mean(rr) if rr else float("nan")
        return out

    allc, no_cell, no_seed = floor(), floor(skip_cell=True), floor(skip_seed=True)
    within = {}
    for m in METRICS:
        v = data.get((*cell, m), {})
        clean = {k: x for k, x in v.items() if k != seed}
        within[m] = {
            "confounded_seed_value": v.get(seed),
            "clean_seed_values": clean,
            "clean_range": (max(clean.values()) - min(clean.values())) if len(clean) >= 2 else None,
            "confounded_inside_clean_range": (
                min(clean.values()) <= v[seed] <= max(clean.values())
                if len(clean) >= 2 and seed in v else None),
        }
    return {"cell": list(cell), "confounded_seed": seed,
            "all_cells": allc, "excluding_cell": no_cell, "excluding_seed": no_seed,
            "delta_excluding_cell": {m: no_cell[m] - allc[m] for m in METRICS},
            "within_cell": within}


def build() -> dict:
    with open(SEEDS_CSV) as fh:
        raw_rows = list(csv.DictReader(fh))
    data = load(SEEDS_CSV)
    so, co, sc = seed_only_ranges(data), column_ranges(data), sign_conservation(data)
    cells = sorted({(a, g) for (a, g, m) in data})
    all_seeds = sorted({s for v in data.values() for s in v}, key=int)
    seeds = [BASE_SEED] + [s for s in all_seeds if s != BASE_SEED]
    runs = {(a, g, s) for (a, g, m), values in data.items() for s in values}
    clips = sorted({int(r["n_clips"]) for r in raw_rows})
    unexpected_metrics = sorted({r["metric"] for r in raw_rows} - set(METRICS))
    expected_means = len(cells) * len(seeds) * len(METRICS)
    if unexpected_metrics:
        raise ValueError(f"unexpected metrics in {SEEDS_CSV}: {unexpected_metrics}")
    expected_cells = {
        (arch, column)
        for arch in EXPECTED_ARCHITECTURES
        for column in EXPECTED_COLUMNS
    }
    if set(cells) != expected_cells:
        missing = sorted(expected_cells - set(cells))
        extra = sorted(set(cells) - expected_cells)
        raise ValueError(
            f"wrong matrix cells in {SEEDS_CSV}: missing={missing}, extra={extra}")
    if set(seeds) != set(EXPECTED_SEEDS):
        raise ValueError(
            f"wrong seed set in {SEEDS_CSV}: found={seeds}, "
            f"expected={list(EXPECTED_SEEDS)}")
    expected_keys = {
        (arch, column, metric, seed)
        for arch, column in expected_cells
        for metric in METRICS
        for seed in EXPECTED_SEEDS
    }
    observed_keys = {
        (a, g, metric, seed)
        for (a, g, metric), values in data.items()
        for seed in values
    }
    if observed_keys != expected_keys:
        missing = sorted(expected_keys - observed_keys)
        extra = sorted(observed_keys - expected_keys)
        raise ValueError(
            f"incomplete matrix keys: missing={missing}, extra={extra}")
    if len(raw_rows) != expected_means:
        raise ValueError(
            f"incomplete matrix: found {len(raw_rows)} metric means, "
            f"expected {expected_means} = {len(cells)} cells x "
            f"{len(seeds)} seeds x {len(METRICS)} metrics")
    if len(clips) != 1:
        raise ValueError(f"n_clips is not uniform across metric means: {clips}")
    return {
        "source_csv": str(SEEDS_CSV.relative_to(PAPER)),
        "source_sha256": hashlib.sha256(SEEDS_CSV.read_bytes()).hexdigest(),
        "seeds": seeds,
        "cells_evaluated": len(cells),
        "runs_evaluated": len(runs),
        "metric_means": len(raw_rows),
        "metrics_evaluated": len(METRICS),
        "clips_per_mean": clips[0],
        "cells_with_two_or_more_seeds": so["PSNR"][1],
        "sensitivity_to_confounded_cell": sensitivity(data),
        "rows": {m: {"seed_only": so[m][0], "seed_only_n": so[m][1],
                     "column": co[m][0], "column_n": co[m][1],
                     "sign_kept": sc[m][0], "sign_total": sc[m][1]}
                 for m in METRICS},
    }


MACROS = PAPER / "elsarticle" / "generated_numbers.tex"


def macros(b: dict) -> str:
    """Emit every figure the prose quotes as a LaTeX macro.

    Regenerating only the table body is not enough: the same counts appear in
    the abstract, the graphical abstract, the highlights, the contributions, the
    results prose and the conclusion. When the campaign grew from 21 to 27 cells
    the table would have updated and those six places would not, so the PDF
    would have carried two different answers to the same question. Defining them
    once here means the manuscript cannot disagree with the data file.
    """
    r = b["rows"]
    kept = sum(r[m]["sign_kept"] for m in METRICS)
    total = sum(r[m]["sign_total"] for m in METRICS)
    seeds = [str(s) for s in b["seeds"]]
    if len(seeds) == 1:
        seed_list = seeds[0]
    elif len(seeds) == 2:
        seed_list = " and ".join(seeds)
    else:
        seed_list = ", ".join(seeds[:-1]) + ", and " + seeds[-1]
    L = [
        "% GENERATED by scripts/make_noisefloor_table.py --- do not edit by hand.",
        f"% source: {b['source_csv']}  sha256 {b['source_sha256']}",
        rf"\newcommand{{\nfSourceSHA}}{{{b['source_sha256']}}}",
        rf"\newcommand{{\nfCells}}{{{b['cells_with_two_or_more_seeds']}}}",
        rf"\newcommand{{\nfSeeds}}{{{len(b['seeds'])}}}",
        rf"\newcommand{{\nfSeedList}}{{{seed_list}}}",
        rf"\newcommand{{\nfRuns}}{{{b['runs_evaluated']}}}",
        rf"\newcommand{{\nfMetrics}}{{{b['metrics_evaluated']}}}",
        rf"\newcommand{{\nfMetricMeans}}{{{b['metric_means']}}}",
        rf"\newcommand{{\nfClipsPerMean}}{{{b['clips_per_mean']}}}",
        rf"\newcommand{{\nfSignKept}}{{{kept}}}",
        rf"\newcommand{{\nfSignTotal}}{{{total}}}",
        rf"\newcommand{{\nfSignReversed}}{{{total - kept}}}",
    ]
    for m in METRICS:
        d = DECIMALS[m]
        L.append(rf"\newcommand{{\nfSeed{m}}}{{{r[m]['seed_only']:.{d}f}}}")
        L.append(rf"\newcommand{{\nfCol{m}}}{{{r[m]['column']:.{d}f}}}")
        L.append(rf"\newcommand{{\nfSign{m}}}{{{r[m]['sign_kept']} of {r[m]['sign_total']}}}")
    # The single most dispersed cell: the sharpest available statement of the
    # argument, and one that moves whenever a seed lands, so it is generated too.
    data = load(SEEDS_CSV)
    worst = max(((max(v.values()) - min(v.values()), a, g, v)
                 for (a, g, m), v in data.items() if m == "PSNR"),
                key=lambda x: x[0])
    spread, warch, wcol, wvals = worst
    L += [
        rf"\newcommand{{\nfWorstCell}}{{{warch.upper()}~$\times$~{wcol}}}",
        rf"\newcommand{{\nfWorstSpread}}{{{spread:.2f}}}",
        # Ordered by EXPECTED_SEEDS, not by sorted(): the seeds are strings, so
        # sorted() gives 2021, 424242, 7 while \nfSeedList declares
        # 2021, 7, 424242. Nothing labels these three values individually, so
        # the mismatch changed no claim --- but it is the same defect that put
        # two columns of the E19 table under each other's seed, and one
        # unlabelled sequence is not a reason to keep the pattern.
        rf"\newcommand{{\nfWorstValues}}{{{', '.join(f'{wvals[k]:.2f}' for k in EXPECTED_SEEDS)}}}",
    ]

    sv = b["sensitivity_to_confounded_cell"]
    w = sv["within_cell"]["PSNR"]
    clean = w["clean_seed_values"]
    other_max_abs = max(
        abs(sv["delta_excluding_cell"][m]) for m in METRICS if m != "PSNR")
    L += [
        rf"\newcommand{{\sensDeltaPSNR}}{{{sv['delta_excluding_cell']['PSNR']:+.3f}}}",
        rf"\newcommand{{\sensOtherMaxAbs}}{{{other_max_abs:.4f}}}",
        rf"\newcommand{{\sensExclPSNR}}{{{sv['excluding_cell']['PSNR']:.3f}}}",
        rf"\newcommand{{\sensConfPSNR}}{{{w['confounded_seed_value']:.3f}}}",
        rf"\newcommand{{\sensCleanLo}}{{{min(clean.values()):.3f}}}" if clean else r"\newcommand{\sensCleanLo}{--}",
        rf"\newcommand{{\sensCleanHi}}{{{max(clean.values()):.3f}}}" if clean else r"\newcommand{\sensCleanHi}{--}",
        rf"\newcommand{{\sensCleanRange}}{{{w['clean_range']:.3f}}}" if w["clean_range"] else r"\newcommand{\sensCleanRange}{--}",
        rf"\newcommand{{\sensGap}}{{{abs(w['confounded_seed_value'] - min(clean.values())):.4f}}}" if clean else r"\newcommand{\sensGap}{--}",
    ]
    return "\n".join(L) + "\n"


def latex(b: dict) -> str:
    return "\n".join(
        rf"{m:<5} & \nfSeed{m} & \nfCol{m} & \nfSign{m} \\"
        for m in METRICS)


def check_synced(b: dict) -> list[str]:
    """Return synchronization errors without modifying any file."""
    errors = []
    expected_macros = macros(b)
    if not MACROS.exists():
        errors.append(f"missing generated macro file: {MACROS}")
    elif MACROS.read_text() != expected_macros:
        errors.append(
            f"{MACROS} does not match {SEEDS_CSV}; run with --write")

    tex = TEX.read_text()
    match = TABLE_PATTERN.search(tex)
    if not match:
        errors.append(f"tab:noisefloor block not found in {TEX}")
    elif match.group(2).strip() != latex(b).strip():
        errors.append(
            f"tab:noisefloor in {TEX} is not macro-driven or is out of sync")

    required = {
        TEX: (
            r"\input{generated_numbers}",
            r"\nfRuns{} cell--seed",
            r"\nfMetricMeans{} metric means",
            r"\sensDeltaPSNR",
            r"\sensOtherMaxAbs",
            r"\nfSignKept/\nfSignTotal",
        ),
    }
    # One source now, so the supplement's former requirements move here: the
    # appendix text lives in the same file and must still quote the macros.
    required[TEX] = required[TEX] + (
        r"\nfSignKept{} of \nfSignTotal{}",
        r"\nfSourceSHA",
    )
    contents = {TEX: tex}
    for path, snippets in required.items():
        for snippet in snippets:
            if snippet not in contents[path]:
                errors.append(f"{path} is missing generated reference: {snippet}")

    stale_literals = {
        TEX: (
            "45 of 72 dependent sign",
            "45/72 imply",
            "27 cell--seed",
            "108 metric means",
            "by 0.078\\,dB",
        ),
    }
    stale_literals[TEX] = stale_literals[TEX] + (
        "45 of 72 preserve",
        "27 reverse it",
        "all 27 cell--seed",
        "the 108 metric means from 9 cells",
    )
    for path, literals in stale_literals.items():
        for literal in literals:
            if literal in contents[path]:
                errors.append(f"{path} retains a manual E18 value: {literal}")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true",
                       help="rewrite the table block and generated macros")
    modes.add_argument("--check", action="store_true",
                       help="verify that CSV, generated macros and LaTeX agree")
    modes.add_argument("--json", action="store_true")
    args = ap.parse_args()

    b = build()
    if args.json:
        print(json.dumps(b, indent=2))
        return 0

    body = latex(b)
    if args.check:
        errors = check_synced(b)
        if errors:
            for error in errors:
                print(f"ERROR: {error}", file=sys.stderr)
            return 1
        print(
            f"OK: E18 figures synchronized with {b['source_csv']} "
            f"(sha256 {b['source_sha256'][:16]})")
        return 0

    print(f"% generated by scripts/make_noisefloor_table.py from "
          f"{b['source_csv']} (sha256 {b['source_sha256'][:16]})")
    print(f"% {b['cells_with_two_or_more_seeds']} cells with >=2 seeds; "
          f"seeds {', '.join(b['seeds'])}")
    print(body)

    if args.write:
        tex = TEX.read_text()
        if not TABLE_PATTERN.search(tex):
            print("\ntab:noisefloor block not found; nothing written")
            return 1
        tex = TABLE_PATTERN.sub(
            lambda m: m.group(1) + body + "\n" + m.group(3), tex, count=1)
        TEX.write_text(tex)
        MACROS.write_text(macros(b))
        print(f"\nwrote {TEX}")
        print(f"wrote {MACROS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
