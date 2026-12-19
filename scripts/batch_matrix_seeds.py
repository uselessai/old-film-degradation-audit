#!/usr/bin/env python
"""E18 — multi-seed replicates of the complete 3×3 MATRIX.

The matrix of the cross-training table and the 82–92% decomposition rested on
ONE realisation per cell (seed 2021). This batch retrains the 9 cells with 2
new, VERY DIFFERENT seeds (7 and 424242) = 18 trainings of 20k iterations, to
give the table mean±σ and to bring the variance between trainings into the
decomposition.

The specification of each cell does NOT come from configs/*.yaml (some were
overwritten later — checked 2026-07-20: the YAML of ct_mamba_data_rtn no longer
matches its log) but from the actual training LOGS of the official cells,
extracted on 2026-07-20:

  cell            online  batch  data
  rrtn×RRTN       yes     4      clean REDS (the dataloader degrades)
  rrtn×RTN        no      4      cross_train_data_20260520_142038/rtn
  rrtn×MAMBA      no      4      cross_train_data_mamba_v4/mamba   (E10, _4)
  rtn ×RRTN       no      1      cross_train_data_20260520_142038/rrtn
  rtn ×RTN        yes     1      clean REDS
  rtn ×MAMBA      no      1      cross_train_data_mamba_v4/mamba
  mamba×RRTN      no      3      cross_train_data_20260520_142038/rrtn
  mamba×RTN       no      3      cross_train_data_20260520_142038/rtn
  mamba×MAMBA     yes     3      clean REDS (native; the official 2021 is the
                                 ckpt@20k of RNN_Swin_4_reds_320x180)

Usage (mamba and rrtn fit together on a 49 GB GPU; rtn afterwards):
  python batch_matrix_seeds.py --list
  python batch_matrix_seeds.py --run --arch mamba --force
  python batch_matrix_seeds.py --run --arch rrtn --force
  python batch_matrix_seeds.py --run --arch rtn      # once the other two have finished

When everything has finished:
  python batch_matrix_seeds.py --analyze
  → data/AL_matriz_semillas.csv (+ _resumen with mean±σ per cell×metric)

CDC is not computed by this batch; the inferences stay in OUTPUT/ms_* and
metricas/fair_eval/matrix_seeds/ for a later analysis.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import batch_sota_ablation as bsa  # noqa: E402

PY = bsa.PY
PROJECT = bsa.PROJECT
FAIR = bsa.FAIR
LOGDIR = bsa.LOGDIR
HERR = PROJECT / "herramientas"

SEEDS_NEW = [7, 424242]     # far apart from each other and from the 2021/2022/2023 used before
SEED_BASE = 2021            # the official matrix

REDS_TRAIN = Path("<DATA_ROOT>/REDS/COMPARACION/ORIGINALES/train")
CT_DATA = PROJECT / "cross_train_data_20260520_142038"
CT_V4 = PROJECT / "cross_train_data_mamba_v4"
NOREF_20CLIPS = PROJECT / "dataset" / "cine_real_20clips"

# Base YAML per architecture for the fields that are NOT data fields.
# Checked 2026-07-20 that these three match the logs of their cells.
BASE_YAML = {
    "rrtn": bsa.RRTN_REPO / "configs" / "ct_rrtn_data_rrtn_20260527_144043.yaml",
    "rtn": bsa.RTN_REPO / "configs" / "ct_rtn_data_rtn_20260527_081221.yaml",
    "mamba": bsa.MAMBA_REPO / "configs" / "RNN_Swin_4_reds_320x180.yaml",
}

# (arch, regime, online, gt_root, lq_root, batch) — from the block checked above
CELLS = [
    ("rrtn", "RRTN", True, REDS_TRAIN, REDS_TRAIN, 4),
    ("rrtn", "RTN", False, CT_DATA / "rtn/GT/train", CT_DATA / "rtn/LQ/train", 4),
    ("rrtn", "MAMBA", False, CT_V4 / "mamba/GT/train", CT_V4 / "mamba/LQ/train", 4),
    ("rtn", "RRTN", False, CT_DATA / "rrtn/GT/train", CT_DATA / "rrtn/LQ/train", 1),
    ("rtn", "RTN", True, REDS_TRAIN, REDS_TRAIN, 1),
    ("rtn", "MAMBA", False, CT_V4 / "mamba/GT/train", CT_V4 / "mamba/LQ/train", 1),
    ("mamba", "RRTN", False, CT_DATA / "rrtn/GT/train", CT_DATA / "rrtn/LQ/train", 3),
    ("mamba", "RTN", False, CT_DATA / "rtn/GT/train", CT_DATA / "rtn/LQ/train", 3),
    ("mamba", "MAMBA", True, REDS_TRAIN, REDS_TRAIN, 3),
]

METRICS = ["PSNR", "SSIM", "LPIPS", "DISTS"]

# official per_cell files (seed 2021) of the current table (MAMBA column = v4/E10)
OFFICIAL_2021 = {
    ("rrtn", "RRTN"): FAIR / "cross_arch" / "per_cell_rrtn__RRTN.csv",
    ("rrtn", "RTN"): FAIR / "cross_arch" / "per_cell_rrtn__RTN.csv",
    ("rrtn", "MAMBA"): FAIR / "columna_mamba_v4" / "per_cell_rrtn__MAMBA_V4.csv",
    ("rtn", "RRTN"): FAIR / "cross_arch" / "per_cell_rtn__RRTN.csv",
    ("rtn", "RTN"): FAIR / "cross_arch" / "per_cell_rtn__RTN.csv",
    ("rtn", "MAMBA"): FAIR / "columna_mamba_v4" / "per_cell_rtn__MAMBA_V4.csv",
    ("mamba", "RRTN"): FAIR / "cross_arch" / "per_cell_mamba__RRTN.csv",
    ("mamba", "RTN"): FAIR / "cross_arch" / "per_cell_mamba__RTN.csv",
    ("mamba", "MAMBA"): FAIR / "cross_arch" / "per_cell_mamba__MAMBA.csv",
}


def cell_name(arch: str, regime: str, seed: int) -> str:
    return f"ms_{arch}_data_{regime.lower()}_s{seed}"


def make_config(arch: str, regime: str, online: bool, gt: Path, lq: Path,
                batch: int, seed: int) -> Path:
    """Config of the reseeded cell: the arch's base + the checked data fields +
    seed. If it already exists it is NOT regenerated (frozen config = record of the arm)."""
    repo = bsa.ARCH[arch]["repo"]
    name = cell_name(arch, regime, seed)
    dst = repo / "configs" / f"{name}.yaml"
    if dst.exists():
        return dst
    with open(BASE_YAML[arch]) as fh:
        cfg = yaml.safe_load(fh)

    tr = cfg["datasets"]["train"]
    tr["dataroot_gt"] = str(gt)
    tr["dataroot_lq"] = str(gt if online else lq)
    tr["use_precomputed_lq_in_train"] = not online
    tr["batch_size_per_gpu"] = batch
    tr["texture_template"] = bsa.NOISE_DATA
    gs = tr.get("gt_size")
    if gs and (gs[0] > 128 or gs[1] > 128):
        tr["gt_size"] = [128, 128]

    cfg.setdefault("trainer", {})["max_iters"] = bsa.MAX_ITERS
    cfg.setdefault("logger", {})["save_checkpoint_freq"] = 5000.0
    cfg["distributed"] = False
    early = cfg.get("trainer", {}).get("early_stop_vs_target_log", {})
    if early:
        early["enabled"] = False
        early["raise_error"] = False
    cfg["seed"] = seed

    with open(dst, "w") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
    bsa.log(f"config generado: {dst} (seed={seed}, online={online}, batch={batch})")
    return dst


def eval_arch_seed(arch: str, seed: int, dry: bool = False) -> None:
    """Evaluate the three cells of (arch, seed): full-reference on the fair test set and
    no-reference on the 20 real-film clips (the same input as the matrix table)."""
    out_dir = FAIR / "matrix_seeds" / f"{arch}_s{seed}"
    cells = [(a, r) for a, r, *_ in CELLS if a == arch]
    missing = [r for _, r in cells
               if not bsa.ckpt_path(cell_name(arch, r, seed), arch).exists()]
    if missing:
        bsa.log(f"[eval:{arch}_s{seed}] checkpoints missing {missing} — postponed")
        return
    if (out_dir / "comparison_crossarch.csv").exists():
        bsa.log(f"[eval:{arch}_s{seed}] already exists — skipping")
        return
    extra = [f"{arch}:MS_{r}:{bsa.ARCH[arch]['repo'] / 'OUTPUT' / cell_name(arch, r, seed)}"
             for _, r in cells]
    cmd = [PY, str(HERR / "eval_fair_cross_arch.py"),
           "--iter", str(bsa.MAX_ITERS), "--out", str(out_dir),
           "--only", "MS_", "--noref-input", str(NOREF_20CLIPS),
           "--extra-cells", *extra]
    bsa.log(f"[eval:{arch}_s{seed}] → {out_dir}")
    if dry:
        bsa.log(f"  (dry-run) cmd: {' '.join(cmd)}")
        return
    log_path = LOGDIR / f"eval_ms_{arch}_s{seed}.log"
    with open(log_path, "a") as fh:
        fh.write(f"\n===== {time.strftime('%F %T')} cmd: {' '.join(cmd)}\n")
        fh.flush()
        rc = subprocess.call(cmd, cwd=str(PROJECT), stdout=fh, stderr=subprocess.STDOUT)
    bsa.log(f"[eval:{arch}_s{seed}] rc={rc}")


def run(arch: str, dry: bool = False, force: bool = False) -> None:
    busy = bsa.gpu_busy()
    if busy and not dry and not force:
        bsa.log(f"GPU busy, not starting (use --force to share it): {busy}")
        sys.exit(1)
    queue = [(a, r, on, gt, lq, b, s)
             for s in SEEDS_NEW for a, r, on, gt, lq, b in CELLS if a == arch]
    pending = []
    for a, r, on, gt, lq, b, s in queue:
        name = cell_name(a, r, s)
        make_config(a, r, on, gt, lq, b, s)
        ok = bsa.train_arm(name, a, {}, dry=dry)
        if not ok:
            bsa.log(f"[FAIL] {name} — the queue goes on (retried at the end)")
            pending.append((a, r, on, gt, lq, b, s))
        # evaluate the seed's three cells as soon as they are complete
        if not dry:
            eval_arch_seed(a, s)
    # one retry for transient failures (e.g. OOM while sharing the GPU:
    # by the end of the queue the other architecture has probably finished)
    for a, r, on, gt, lq, b, s in pending:
        name = cell_name(a, r, s)
        bsa.log(f"[retry] {name}")
        bsa.train_arm(name, a, {}, dry=dry)
        if not dry:
            eval_arch_seed(a, s)
    if not dry:
        for s in SEEDS_NEW:
            eval_arch_seed(arch, s)
    bsa.log(f"batch matrix-seeds {arch} finished. Once all 3 archs are done: --analyze")


def list_status() -> None:
    for s in [SEED_BASE] + SEEDS_NEW:
        print(f"— seed {s}:")
        for a, r, *_ in CELLS:
            if s == SEED_BASE:
                have = OFFICIAL_2021[(a, r)].exists()
                extra = "(oficial Tabla 7)" if have else "(FALTA per_cell oficial)"
            else:
                have = bsa.ckpt_path(cell_name(a, r, s), a).exists()
                ev = (FAIR / "matrix_seeds" / f"{a}_s{s}" / "comparison_crossarch.csv").exists()
                extra = "eval ✔" if ev else ""
            print(f"   {'✔' if have else '·'} {a:6s} × {r:6s} {extra}")


def _percell(arch: str, regime: str, seed: int) -> pd.DataFrame | None:
    if seed == SEED_BASE:
        p = OFFICIAL_2021[(arch, regime)]
    else:
        p = FAIR / "matrix_seeds" / f"{arch}_s{seed}" / f"per_cell_{arch}__MS_{regime}.csv"
    if not p.exists():
        return None
    return pd.read_csv(p).set_index("clip")


def analyze() -> None:
    out = PROJECT / "paper" / "data" / "AL_matriz_semillas.csv"
    rows = []
    for a, r, *_ in CELLS:
        for s in [SEED_BASE] + SEEDS_NEW:
            df = _percell(a, r, s)
            if df is None:
                continue
            for m in METRICS:
                if m in df.columns:
                    rows.append({"arch": a, "regime": r, "seed": s, "metric": m,
                                 "media": df[m].mean(), "n_clips": len(df)})
    if not rows:
        print("No data yet (did the trainings and evaluations run?)")
        return
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    piv = (df.groupby(["arch", "regime", "metric"])["media"]
             .agg(n_seeds="count", media_seeds="mean", sd_seeds="std").reset_index())
    piv.to_csv(out.with_name("AL_matriz_semillas_resumen.csv"), index=False)
    print("Mean ± σ across seeds per cell×metric (full-reference):")
    print(piv.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\n→ {out}\n→ {out.with_name('AL_matriz_semillas_resumen.csv')}")
    print("\nNext: the matrix table with ±σ, and the analysis of variance rerun "
          "with seed as a factor.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", action="store_true")
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--list", action="store_true")
    g.add_argument("--analyze", action="store_true")
    ap.add_argument("--arch", choices=["rrtn", "rtn", "mamba"],
                    help="required with --run/--dry-run: the architecture this queue trains")
    ap.add_argument("--force", action="store_true",
                    help="start even if another process is on the GPU (share it)")
    args = ap.parse_args()
    if args.list:
        list_status()
    elif args.analyze:
        analyze()
    else:
        if not args.arch:
            ap.error("--run/--dry-run requieren --arch (mamba|rrtn|rtn)")
        run(args.arch, dry=args.dry_run, force=args.force)


if __name__ == "__main__":
    main()
