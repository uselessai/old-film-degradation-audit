#!/usr/bin/env python
"""Re-score the E18 matrix under corrected evaluation geometry.

Companion to ``e19_geometry_sensitivity.py``, which showed that the lineage's
inherited evaluation resize decides the direction of E19's primary perceptual
endpoint. E18 is the larger claim --- nine nominal cells at three seeds, and the
comparison that withdrew the factorial reading of the original matrix --- so the
same question has to be asked of it: does the reported variability survive
scoring in the ground truth's own geometry?

Neither retraining nor re-inference is needed. All 27 cells' output frames are on
disk at 640x368; the frozen bank is 320x180. Each frame pair is scored twice:

    legacy     output 640x368  vs  GT 320x180 stretched to 640x368   (published)
    corrected  output 640x368 resampled to 320x180  vs  GT 320x180   (native)

Cell discovery is verified, not assumed. Every cell carries a released
``per_cell_*.csv`` of legacy per-clip values, and this script matches its own
legacy column against that file clip by clip. A cell whose legacy column does not
reproduce is not reported: its inference directory is not the one that produced
the published numbers, and a mis-mapped directory would silently yield a
confident wrong answer --- which is the defect class this article is about.

    python e18_geometry_sensitivity.py            # score and write the CSV
    python e18_geometry_sensitivity.py --cells 3  # smoke-test the mapping first
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

import cv2

PAPER = Path(__file__).resolve().parents[1]
PROJECT = PAPER.parent
FAIR = PROJECT / "metricas" / "fair_eval"
GT_ROOT = PROJECT / "dataset" / "fair_testset" / "GT"
OUT = PAPER / "data" / "e18_geometry_sensitivity.csv"
FROZEN = PAPER / "data" / "AL_matriz_semillas.csv"

METRICS = ("PSNR", "SSIM", "LPIPS", "DISTS")
BETTER = {"PSNR": "higher", "SSIM": "higher", "LPIPS": "lower", "DISTS": "lower"}
ARCHS = ("rrtn", "rtn", "mamba")
REGIMES = ("RRTN", "RTN", "MAMBA")
SEEDS = ("2021", "7", "424242")
TOL = {"PSNR": 5e-3, "SSIM": 5e-5, "LPIPS": 5e-5, "DISTS": 5e-5}

#: Seed-2021 cells. The launcher's OFFICIAL_2021 map names the released per-clip
#: file for each; the inference directory beside it is the one that produced it.
#: Both are given so the reproduction check can confirm the pairing.
CELLS_2021 = {
    ("rrtn", "RRTN"):  ("cross_arch", "cax_ct_rrtn_data_rrtn_20260527_144043", "per_cell_rrtn__RRTN.csv"),
    ("rrtn", "RTN"):   ("cross_arch", "cax_ct_rrtn_data_rtn_20260523_092639", "per_cell_rrtn__RTN.csv"),
    ("rrtn", "MAMBA"): ("columna_mamba_v4", "cax_ct_rrtn_data_mamba_20260708_172136", "per_cell_rrtn__MAMBA_V4.csv"),
    ("rtn", "RRTN"):   ("cross_arch", "ct_rtn_data_rrtn_20260523_092939", "per_cell_rtn__RRTN.csv"),
    ("rtn", "RTN"):    ("cross_arch", "ct_rtn_data_rtn_20260527_081221", "per_cell_rtn__RTN.csv"),
    ("rtn", "MAMBA"):  ("columna_mamba_v4", "ct_rtn_data_mamba_20260708_172436", "per_cell_rtn__MAMBA_V4.csv"),
    ("mamba", "RRTN"): ("cross_arch", "ct_mamba_data_rrtn_20260524_162802", "per_cell_mamba__RRTN.csv"),
    ("mamba", "RTN"):  ("cross_arch", "ct_mamba_data_rtn_20260527_080804", "per_cell_mamba__RTN.csv"),
    ("mamba", "MAMBA"): ("cross_arch", "RNN_Swin_4_reds_320x180", "per_cell_mamba__MAMBA.csv"),
}


def cell_paths(arch: str, regime: str, seed: str):
    """(candidate LQ roots, released per-clip CSV) for one cell.

    Several inference directories hold more than one ``test_results_*`` tree ---
    a re-run at a different iteration, or a leftover. They give different
    numbers, so taking the first sorted match would silently score the wrong
    checkpoint. All candidates are returned and :func:`pick_root` selects the one
    whose legacy column reproduces the released file; if none does, the cell is
    not reported.
    """
    if seed == "2021":
        campaign, infdir, percell = CELLS_2021[(arch, regime)]
        base = FAIR / campaign
        root, csv_path = base / "inference" / infdir, base / percell
    else:
        base = FAIR / "matrix_seeds" / f"{arch}_s{seed}"
        csv_path = base / f"per_cell_{arch}__MS_{regime}.csv"
        # RRTN's directories carry a "cax_" prefix that RTN's and MambaOFR's do
        # not. Hard-coding one shape silently dropped six cells as "no inference
        # directory" --- a missing-data report caused by the reader, not the
        # data. Matched by suffix instead, so any prefix resolves.
        stem = f"ms_{arch}_data_{regime.lower()}_s{seed}"
        roots = [d for d in sorted((base / "inference").glob(f"*{stem}"))
                 if d.is_dir()]
        return ([c for r in roots for c in sorted(r.glob("test_results_*/LQ"))
                 if c.is_dir()], csv_path)
    return [c for c in sorted(root.glob("test_results_*/LQ")) if c.is_dir()], csv_path


def pick_root(candidates: list[Path], released: dict) -> Path | None:
    """Cheap PSNR probe on one clip to identify the tree that was published.

    Grayscale PSNR only, one clip: enough to discriminate between checkpoints
    that differ by tenths of a dB, and it costs no GPU. The full two-geometry
    scoring then runs once, on the right tree.
    """
    if not released:
        return candidates[0] if len(candidates) == 1 else None
    probe = sorted(released)[0]
    target = released[probe].get("PSNR")
    if target is None:
        return candidates[0] if len(candidates) == 1 else None
    for cand in candidates:
        clip_dir, gt_dir = cand / probe, GT_ROOT / probe
        if not clip_dir.is_dir() or not gt_dir.is_dir():
            continue
        vals = []
        for frame in sorted(clip_dir.glob("*.png")):
            gt_path = gt_dir / frame.name
            if not gt_path.is_file():
                continue
            o, g = cv2.imread(str(frame)), cv2.imread(str(gt_path))
            if o is None or g is None:
                continue
            g = cv2.resize(g, (o.shape[1], o.shape[0]), interpolation=cv2.INTER_AREA)
            og = cv2.cvtColor(o, cv2.COLOR_BGR2GRAY).astype("float32")
            gg = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY).astype("float32")
            mse = float(((og - gg) ** 2).mean())
            vals.append(20 * math.log10(255.0 / math.sqrt(mse)) if mse else float("inf"))
        if vals and abs(statistics.fmean(vals) - target) <= TOL["PSNR"]:
            return cand
    return None


def released_per_clip(path: Path) -> dict:
    """Published legacy per-clip metrics, keyed by clip."""
    if not path.is_file():
        return {}
    out = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            clip = r.get("clip") or r.get("scene") or r.get("escena")
            if clip is None:
                continue
            row = {}
            for m in METRICS:
                v = r.get(m)
                if v not in (None, ""):
                    row[m] = float(v)
            if row:
                out[str(clip)] = row
    return out


def score_cell(engine, root: Path):
    """Per-clip means under both geometries."""
    per_clip = {}
    for clip_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        gt_dir = GT_ROOT / clip_dir.name
        if not gt_dir.is_dir():
            continue
        acc = {"legacy": [], "corrected": []}
        for frame in sorted(clip_dir.glob("*.png")):
            gt_path = gt_dir / frame.name
            if not gt_path.is_file():
                continue
            out_bgr, gt_bgr = cv2.imread(str(frame)), cv2.imread(str(gt_path))
            if out_bgr is None or gt_bgr is None:
                continue
            gt_up = cv2.resize(gt_bgr, (out_bgr.shape[1], out_bgr.shape[0]),
                               interpolation=cv2.INTER_AREA)
            acc["legacy"].append(engine.compute(out_bgr, gt_up, allow_resize=False))
            out_native = cv2.resize(out_bgr, (gt_bgr.shape[1], gt_bgr.shape[0]),
                                    interpolation=cv2.INTER_AREA)
            acc["corrected"].append(engine.compute(out_native, gt_bgr, allow_resize=False))
        if acc["legacy"]:
            per_clip[clip_dir.name] = {
                geom: {m: statistics.fmean(r[m] for r in acc[geom]) for m in METRICS}
                for geom in ("legacy", "corrected")}
    return per_clip


def verify(per_clip: dict, released: dict) -> list[str]:
    """Clip-by-clip agreement of the legacy column with the released file."""
    if not released:
        return ["no released per-clip file to check against"]
    problems = []
    common = set(per_clip) & set(released)
    if not common:
        return [f"no clip names in common (mine {sorted(per_clip)[:3]}, "
                f"released {sorted(released)[:3]})"]
    for clip in sorted(common):
        for m in METRICS:
            if m not in released[clip]:
                continue
            mine, pub = per_clip[clip]["legacy"][m], released[clip][m]
            if abs(mine - pub) > TOL[m]:
                problems.append(f"clip {clip} {m}: mine {mine:.6f} vs released {pub:.6f}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", type=int, default=0,
                    help="score only the first N cells (mapping smoke test)")
    ap.add_argument("--resume", action="store_true",
                    help="keep cells already present in the CSV and score only "
                         "the missing ones; each kept cell passed the same "
                         "reproduction check when it was written")
    args = ap.parse_args()

    existing: dict = {}
    if args.resume and OUT.is_file():
        for r in csv.DictReader(open(OUT)):
            existing.setdefault((r["arch"], r["regime"], r["seed"]), []).append(r)
        print(f"resuming: {len(existing)} cells already scored", file=sys.stderr)

    sys.path.insert(0, str(PROJECT / "herramientas"))
    import torch
    from eval_fair_testset import Metrics
    device = "cuda" if torch.cuda.is_available() else "cpu"
    engine = Metrics(device)
    print(f"scoring on {device}", file=sys.stderr)

    rows, rejected, done = [], [], 0
    for seed in SEEDS:
        for arch in ARCHS:
            for regime in REGIMES:
                if args.cells and done >= args.cells:
                    break
                tag = f"{arch}x{regime} s{seed}"
                if (arch, regime, seed) in existing:
                    rows.extend(existing[(arch, regime, seed)])
                    done += 1
                    continue
                candidates, percell = cell_paths(arch, regime, seed)
                if not candidates:
                    rejected.append(f"{tag}: no inference directory")
                    continue
                released = released_per_clip(percell)
                root = pick_root(candidates, released)
                if root is None:
                    rejected.append(
                        f"{tag}: none of {len(candidates)} result trees reproduces "
                        f"the released per-clip file")
                    continue
                print(f"  {tag} …", file=sys.stderr)
                per_clip = score_cell(engine, root)
                if not per_clip:
                    rejected.append(f"{tag}: no scorable clips")
                    continue
                problems = verify(per_clip, released)
                if problems:
                    rejected.append(f"{tag}: legacy does not reproduce "
                                    f"({len(problems)} mismatches, first: {problems[0]})")
                    continue
                done += 1
                for geom in ("legacy", "corrected"):
                    row = {"arch": arch, "regime": regime, "seed": seed, "geometry": geom,
                           "n_clips": len(per_clip)}
                    for m in METRICS:
                        row[m] = f"{statistics.fmean(c[geom][m] for c in per_clip.values()):.10f}"
                    rows.append(row)

    if rejected:
        print("\nCELLS NOT REPORTED (legacy column did not reproduce):", file=sys.stderr)
        for r in rejected:
            print(f"  {r}", file=sys.stderr)

    if not rows:
        print("no cell reproduced; nothing written", file=sys.stderr)
        return 2

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps({"cells_reported": done, "cells_rejected": len(rejected)}, indent=2))
    print(f"wrote {OUT}", file=sys.stderr)
    return 0 if not rejected else 1


if __name__ == "__main__":
    raise SystemExit(main())
