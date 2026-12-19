#!/usr/bin/env python
"""Re-score E19's existing outputs under corrected evaluation geometry.

The lineage's evaluation path calls ``resize_368_short_side``: it sets the short
side to 368 and then truncates the long side to a multiple of 16, so a 320x180
frame becomes 640x368 rather than the aspect-preserving 654x368. The ratio falls
from 1.7778 to 1.7391, a 2.174% reduction. Every full-reference number published
in this lineage is computed in that squeezed geometry, because the harness
stretches the ground truth to match the model's output before comparing.

The ``geometry`` gate reports this as FAIL. The article's position is that a red
gate forbids interpreting a number as something it is not, rather than forbidding
its report --- but that position is only defensible if someone checks whether the
contrasts survive correct geometry. Two independent reviews asked the obvious
question: the check needs no retraining, so why was it not run?

It needs no re-inference either. The 10,080 output frames of the strict campaign
are on disk at 640x368. This script scores each pair twice:

    legacy     output 640x368  vs  GT 320x180 stretched to 640x368   (published)
    corrected  output 640x368 resampled to 320x180  vs  GT 320x180   (native)

The second maps the retained output to the ground truth's own grid. It does not
undo the squeeze exactly: 640/320 is 2, whereas 368/180 is about 2.044, and the
lost geometry cannot be reconstructed from the retained raster. It also does
not correct what the *model* saw: both arms were trained and inferred through
the squeezed path, and re-running that would need inference. What it tests is
whether the *measured contrast* between the two arms is sensitive to the
evaluator's geometry.

The legacy column is the control. If it does not reproduce the frozen CSV to
within floating-point tolerance, the corrected column is not trustworthy either
and the script says so and exits non-zero.

    python e19_geometry_sensitivity.py            # score and write the CSV
    python e19_geometry_sensitivity.py --check    # verify the CSV is current
    python e19_geometry_sensitivity.py --manifest-only --project-root PATH
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import cv2
import numpy as np

PAPER = Path(__file__).resolve().parents[1]
PROJECT = PAPER.parent
RESULTS = PROJECT / "metricas" / "fair_eval" / "e19_prefix_vs_window_strict_v1"
INFERENCE = RESULTS / "inference"
GT_ROOT = PROJECT / "dataset" / "fair_testset" / "GT"
FROZEN = RESULTS / "e19_paired_deltas_by_seed.csv"
OUT = PAPER / "data" / "e19_geometry_sensitivity.csv"

METRICS = ("PSNR", "SSIM", "LPIPS", "DISTS")
BETTER = {"PSNR": "higher", "SSIM": "higher", "LPIPS": "lower", "DISTS": "lower"}
SEED_ORDER = ("2021", "7", "424242")
ARMS = ("legacy", "window")
#: The published deltas are window minus legacy; tolerance for calling the
#: legacy reproduction identical. PSNR is in dB, the rest in native units.
TOL = {"PSNR": 5e-3, "SSIM": 5e-5, "LPIPS": 5e-5, "DISTS": 5e-5}
EXPECTED_OUTPUT_HW = (368, 640)
EXPECTED_REFERENCE_HW = (180, 320)


def configure_project(project_root: Path) -> None:
    """Resolve large, unbundled inputs from an explicit experiment root."""
    global PROJECT, RESULTS, INFERENCE, GT_ROOT, FROZEN
    PROJECT = Path(project_root).resolve()
    RESULTS = PROJECT / "metricas" / "fair_eval" / "e19_prefix_vs_window_strict_v1"
    INFERENCE = RESULTS / "inference"
    GT_ROOT = PROJECT / "dataset" / "fair_testset" / "GT"
    FROZEN = RESULTS / "e19_paired_deltas_by_seed.csv"


def arm_dir(arm: str, seed: str) -> Path:
    """Clip root for one arm.

    The harness writes ``<arm>/test_results_<templen>_<iter>/LQ/<clip>/<frame>``.
    Resolved by search rather than by hard-coding the middle segments, so a
    different temporal length or iteration budget does not silently score zero
    clips --- which is how this script failed the first time it ran.
    """
    base = INFERENCE / f"e19_{arm}_s{seed}"
    candidates = [path for path in sorted(base.glob("test_results_*/LQ"))
                  if path.is_dir()]
    if len(candidates) != 1:
        raise SystemExit(
            f"expected exactly one inference root below {base}, found "
            f"{len(candidates)}: {candidates}")
    return candidates[0]


def paired_manifest(root: Path) -> dict[str, list[tuple[Path, Path]]]:
    """Return every output/reference pair, rejecting incomplete coverage."""
    if not root.is_dir():
        raise SystemExit(f"missing inference root: {root}")
    if not GT_ROOT.is_dir():
        raise SystemExit(f"missing reference root: {GT_ROOT}")
    output_clips = {path.name: path for path in root.iterdir() if path.is_dir()}
    reference_clips = {path.name: path for path in GT_ROOT.iterdir() if path.is_dir()}
    if set(output_clips) != set(reference_clips):
        missing = sorted(set(reference_clips) - set(output_clips))
        extra = sorted(set(output_clips) - set(reference_clips))
        raise SystemExit(f"clip manifest mismatch at {root}: missing={missing}, extra={extra}")
    if not output_clips:
        raise SystemExit(f"empty clip manifest at {root}")

    manifest: dict[str, list[tuple[Path, Path]]] = {}
    for clip in sorted(output_clips):
        outputs = {path.name: path for path in output_clips[clip].glob("*.png")}
        references = {path.name: path for path in reference_clips[clip].glob("*.png")}
        if set(outputs) != set(references):
            missing = sorted(set(references) - set(outputs))
            extra = sorted(set(outputs) - set(references))
            raise SystemExit(
                f"frame manifest mismatch at {root}/{clip}: "
                f"missing={missing}, extra={extra}")
        if not outputs:
            raise SystemExit(f"empty frame manifest at {root}/{clip}")
        manifest[clip] = [(outputs[name], references[name]) for name in sorted(outputs)]
    return manifest


def load_pair(frame: Path, gt_path: Path):
    """Read one pair and enforce the two geometry states being contrasted."""
    out_bgr = cv2.imread(str(frame))
    gt_bgr = cv2.imread(str(gt_path))
    if out_bgr is None or gt_bgr is None:
        raise SystemExit(f"unreadable pair: {frame}, {gt_path}")
    if out_bgr.shape[:2] != EXPECTED_OUTPUT_HW:
        raise SystemExit(
            f"unexpected output shape at {frame}: {out_bgr.shape[:2]}, "
            f"expected {EXPECTED_OUTPUT_HW}")
    if gt_bgr.shape[:2] != EXPECTED_REFERENCE_HW:
        raise SystemExit(
            f"unexpected reference shape at {gt_path}: {gt_bgr.shape[:2]}, "
            f"expected {EXPECTED_REFERENCE_HW}")
    return out_bgr, gt_bgr


def validate_manifests() -> None:
    """Check exact pairing and image geometry without loading metric models."""
    for seed in SEED_ORDER:
        for arm in ARMS:
            manifest = paired_manifest(arm_dir(arm, seed))
            for pairs in manifest.values():
                for frame, gt_path in pairs:
                    load_pair(frame, gt_path)
            frames = sum(len(pairs) for pairs in manifest.values())
            print(f"{arm} seed {seed}: {len(manifest)} clips, {frames} paired "
                  f"frames, output {EXPECTED_OUTPUT_HW}, reference "
                  f"{EXPECTED_REFERENCE_HW}")


def load_engine():
    """The same Metrics class the released harness uses, not a reimplementation."""
    sys.path.insert(0, str(PROJECT / "herramientas"))
    import torch
    from eval_fair_testset import Metrics
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return Metrics(device), device


def score_pair(engine, out_bgr, gt_bgr):
    """Return (legacy, corrected) metric dicts for one output/GT frame pair."""
    # legacy: stretch GT up to the output's squeezed geometry
    gt_up = cv2.resize(gt_bgr, (out_bgr.shape[1], out_bgr.shape[0]),
                       interpolation=cv2.INTER_AREA)
    legacy = engine.compute(out_bgr, gt_up, allow_resize=False)
    # corrected: bring the output back to the ground truth's native geometry
    out_native = cv2.resize(out_bgr, (gt_bgr.shape[1], gt_bgr.shape[0]),
                            interpolation=cv2.INTER_AREA)
    corrected = engine.compute(out_native, gt_bgr, allow_resize=False)
    return legacy, corrected


def score_arm(engine, arm: str, seed: str) -> dict:
    """Clip-level means for one arm, under both geometries."""
    root = arm_dir(arm, seed)
    per_clip = {"legacy": [], "corrected": []}
    for clip, pairs in paired_manifest(root).items():
        acc = {"legacy": [], "corrected": []}
        for frame, gt_path in pairs:
            out_bgr, gt_bgr = load_pair(frame, gt_path)
            leg, cor = score_pair(engine, out_bgr, gt_bgr)
            acc["legacy"].append(leg)
            acc["corrected"].append(cor)
        for geom in ("legacy", "corrected"):
            per_clip[geom].append(
                {m: statistics.fmean(r[m] for r in acc[geom]) for m in METRICS})
    return {geom: {m: statistics.fmean(c[m] for c in per_clip[geom]) for m in METRICS}
            for geom in ("legacy", "corrected")}


def frozen_deltas() -> dict:
    """The published window-minus-legacy deltas, by metric and seed."""
    out: dict[str, dict[str, float]] = {}
    with open(FROZEN) as fh:
        for r in csv.DictReader(fh):
            out.setdefault(r["metric"], {})[r["seed"]] = float(
                r["delta_window_minus_legacy"])
    return out


def build_rows() -> tuple[list[dict], list[str]]:
    engine, device = load_engine()
    print(f"scoring on {device}", file=sys.stderr)
    arms: dict[tuple[str, str], dict] = {}
    for seed in SEED_ORDER:
        for arm in ARMS:
            print(f"  {arm} s{seed} …", file=sys.stderr)
            arms[(arm, seed)] = score_arm(engine, arm, seed)

    published = frozen_deltas()
    rows, problems = [], []
    for m in METRICS:
        for seed in SEED_ORDER:
            leg_d = arms[("window", seed)]["legacy"][m] - arms[("legacy", seed)]["legacy"][m]
            cor_d = arms[("window", seed)]["corrected"][m] - arms[("legacy", seed)]["corrected"][m]
            pub = published[m][seed]
            drift = abs(leg_d - pub)
            if drift > TOL[m]:
                problems.append(
                    f"{m} seed {seed}: legacy reproduction {leg_d:+.6f} differs "
                    f"from the frozen {pub:+.6f} by {drift:.6f} (tol {TOL[m]})")
            rows.append({
                "metric": m, "seed": seed, "better_direction": BETTER[m],
                "published_delta": f"{pub:.10f}",
                "legacy_delta_reproduced": f"{leg_d:.10f}",
                "corrected_delta": f"{cor_d:.10f}",
                "sign_preserved": str(
                    (leg_d > 0) == (cor_d > 0) if leg_d != 0 and cor_d != 0 else False),
                "favours_window_legacy": str((leg_d > 0) == (BETTER[m] == "higher")),
                "favours_window_corrected": str((cor_d > 0) == (BETTER[m] == "higher")),
            })
    return rows, problems


def write_rows(rows: list[dict]) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


TEX_OUT = PAPER / "elsarticle" / "generated_geometry.tex"


def emit_tex(rows: list[dict]) -> str:
    """LaTeX macros and table body, so the prose quotes rather than restates."""
    L = ["% GENERATED by scripts/e19_geometry_sensitivity.py --- do not edit by hand.",
         f"% source: {OUT.name}"]
    body = []
    for m in METRICS:
        sub = [r for r in rows if r["metric"] == m]
        dec = 3 if m == "PSNR" else 4
        leg = [float(r["legacy_delta_reproduced"]) for r in sub]
        cor = [float(r["corrected_delta"]) for r in sub]
        favl = sum(1 for r in sub if r["favours_window_legacy"] == "True")
        favc = sum(1 for r in sub if r["favours_window_corrected"] == "True")
        kept = sum(1 for r in sub if r["sign_preserved"] == "True")
        L += [rf"\newcommand{{\geoLegacy{m}}}{{{statistics.fmean(leg):+.{dec}f}}}",
              rf"\newcommand{{\geoCorr{m}}}{{{statistics.fmean(cor):+.{dec}f}}}",
              rf"\newcommand{{\geoFavLegacy{m}}}{{{favl}}}",
              rf"\newcommand{{\geoFavCorr{m}}}{{{favc}}}",
              rf"\newcommand{{\geoSignsKept{m}}}{{{kept}}}"]
        body.append(
            f"{m} ({'higher' if BETTER[m] == 'higher' else 'lower'} better) & "
            + " & ".join(f"{v:+.{dec}f}" for v in leg) + " & "
            + " & ".join(f"{v:+.{dec}f}" for v in cor)
            + rf" & {favl} of {len(sub)} & {favc} of {len(sub)} \\")
    L.append(r"\newcommand{\geoBody}{%")
    L.extend(body)
    L.append("}")
    return "\n".join(L) + "\n"


def summarise(rows: list[dict]) -> dict:
    out = {}
    for m in METRICS:
        sub = [r for r in rows if r["metric"] == m]
        leg = [float(r["legacy_delta_reproduced"]) for r in sub]
        cor = [float(r["corrected_delta"]) for r in sub]
        out[m] = {
            "legacy_mean": statistics.fmean(leg),
            "corrected_mean": statistics.fmean(cor),
            "signs_preserved": sum(1 for r in sub if r["sign_preserved"] == "True"),
            "favours_window_legacy": sum(
                1 for r in sub if r["favours_window_legacy"] == "True"),
            "favours_window_corrected": sum(
                1 for r in sub if r["favours_window_corrected"] == "True"),
            "n": len(sub),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true",
                    help="verify the released CSV reproduces from the frames")
    ap.add_argument("--project-root", type=Path, default=PROJECT,
                    help="root containing metricas/, dataset/ and herramientas/")
    ap.add_argument("--manifest-only", action="store_true",
                    help="verify exact clip/frame pairing without scoring metrics")
    args = ap.parse_args()
    configure_project(args.project_root)

    if args.manifest_only:
        validate_manifests()
        return 0

    rows, problems = build_rows()
    if problems:
        print("LEGACY REPRODUCTION FAILED --- corrected figures are not trustworthy:",
              file=sys.stderr)
        for p in problems:
            print(f"  {p}", file=sys.stderr)
        return 2

    if args.check:
        if not OUT.is_file():
            print(f"missing {OUT}", file=sys.stderr)
            return 1
        current = list(csv.DictReader(open(OUT)))
        if [dict(r) for r in current] != rows:
            print(f"STALE: {OUT} does not match a fresh scoring", file=sys.stderr)
            return 1
        if not TEX_OUT.is_file() or TEX_OUT.read_text() != emit_tex(rows):
            print(f"STALE: {TEX_OUT} does not match the CSV", file=sys.stderr)
            return 1
        print(f"{OUT.name} is current; legacy column reproduces the frozen deltas")
        return 0

    write_rows(rows)
    TEX_OUT.write_text(emit_tex(rows))
    print(json.dumps(summarise(rows), indent=2))
    print(f"wrote {OUT} and {TEX_OUT}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
