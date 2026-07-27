#!/usr/bin/env python
"""E18 — Réplicas multi-semilla de la MATRIZ 3×3 completa (revisión ronda 4).

Responde a la objeción central de las revisiones del 2026-07-20 (IA2#1/IA3#1-2):
la matriz de la Tabla 7 y la descomposición 82–92% descansan en UNA realización
por celda (seed 2021). Este batch reentrena las 9 celdas con 2 semillas nuevas
MUY DIFERENTES (7 y 424242) = 18 trainings de 20k, para dar a la Tabla 7
media±σ y meter la varianza entre entrenamientos en la descomposición.

La especificación de cada celda NO sale de configs/*.yaml (algunos fueron
sobrescritos después — verificado 2026-07-20: el YAML de ct_mamba_data_rtn ya
no coincide con su log) sino de los LOGS reales de entrenamiento de las celdas
oficiales, extraídos el 2026-07-20:

  celda           online  batch  datos
  rrtn×RRTN       sí      4      REDS limpio (degrada el dataloader)
  rrtn×RTN        no      4      cross_train_data_20260520_142038/rtn
  rrtn×MAMBA      no      4      cross_train_data_mamba_v4/mamba   (E10, _4)
  rtn ×RRTN       no      1      cross_train_data_20260520_142038/rrtn
  rtn ×RTN        sí      1      REDS limpio
  rtn ×MAMBA      no      1      cross_train_data_mamba_v4/mamba
  mamba×RRTN      no      3      cross_train_data_20260520_142038/rrtn
  mamba×RTN       no      3      cross_train_data_20260520_142038/rtn
  mamba×MAMBA     sí      3      REDS limpio (nativa; la 2021 oficial es el
                                 ckpt@20k de RNN_Swin_4_reds_320x180)

Uso (Laura: mamba+rrtn caben juntas en la GPU de 49 GB; rtn después):
  PY=/home/laura/miniconda3/envs/rrtn/bin/python
  $PY paper/scripts/batch_matrix_seeds.py --list
  nohup $PY paper/scripts/batch_matrix_seeds.py --run --arch mamba --force \
      > paper/logs/ms_mamba_$(date +%Y%m%d_%H%M%S).log 2>&1 &
  nohup $PY paper/scripts/batch_matrix_seeds.py --run --arch rrtn --force \
      > paper/logs/ms_rrtn_$(date +%Y%m%d_%H%M%S).log 2>&1 &
  # rtn lo lanza ms_waiter_rtn.sh cuando los dos anteriores terminan

Al terminar todo:
  $PY paper/scripts/batch_matrix_seeds.py --analyze
  → paper/data/AL_matriz_semillas.csv (+ _resumen con media±σ por celda×métrica)

CDC: no lo calcula este batch; las inferencias quedan en OUTPUT/ms_* y
metricas/fair_eval/matrix_seeds/ para pasarles calcular_cdc_crossarch.py
adaptado (análisis posterior).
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

SEEDS_NEW = [7, 424242]     # muy separadas entre sí y de la 2021/2022/2023 usadas antes
SEED_BASE = 2021            # la matriz oficial (Tabla 7)

REDS_TRAIN = Path("/home/laura/CycleGAN/00Databases/REDS/COMPARACION/ORIGINALES/train")
CT_DATA = PROJECT / "cross_train_data_20260520_142038"
CT_V4 = PROJECT / "cross_train_data_mamba_v4"
NOREF_20CLIPS = PROJECT / "dataset" / "cine_real_20clips"

# Base YAML por arquitectura para los campos que NO son de datos.
# Verificado 2026-07-20 que estos tres coinciden con los logs de sus celdas.
BASE_YAML = {
    "rrtn": bsa.RRTN_REPO / "configs" / "ct_rrtn_data_rrtn_20260527_144043.yaml",
    "rtn": bsa.RTN_REPO / "configs" / "ct_rtn_data_rtn_20260527_081221.yaml",
    "mamba": bsa.MAMBA_REPO / "configs" / "RNN_Swin_4_reds_320x180.yaml",
}

# (arch, regime, online, gt_root, lq_root, batch) — del bloque verificado arriba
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

# per_cell oficiales (seed 2021) de la Tabla 7 vigente (columna MAMBA = v4/E10)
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
    """Config de la celda reseed: base del arch + campos de datos verificados +
    seed. Si ya existe NO se regenera (config congelado = registro del arm)."""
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
    """Evalúa el trío de celdas de (arch, seed): full-ref en el testset justo y
    no-ref sobre los 20 clips de cine real (mismo input que la Tabla 7)."""
    out_dir = FAIR / "matrix_seeds" / f"{arch}_s{seed}"
    cells = [(a, r) for a, r, *_ in CELLS if a == arch]
    missing = [r for _, r in cells
               if not bsa.ckpt_path(cell_name(arch, r, seed), arch).exists()]
    if missing:
        bsa.log(f"[eval:{arch}_s{seed}] faltan checkpoints {missing} — se pospone")
        return
    if (out_dir / "comparison_crossarch.csv").exists():
        bsa.log(f"[eval:{arch}_s{seed}] ya existe — saltando")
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
        bsa.log(f"GPU ocupada, no arranco (usa --force para compartir): {busy}")
        sys.exit(1)
    queue = [(a, r, on, gt, lq, b, s)
             for s in SEEDS_NEW for a, r, on, gt, lq, b in CELLS if a == arch]
    pending = []
    for a, r, on, gt, lq, b, s in queue:
        name = cell_name(a, r, s)
        make_config(a, r, on, gt, lq, b, s)
        ok = bsa.train_arm(name, a, {}, dry=dry)
        if not ok:
            bsa.log(f"[FAIL] {name} — la cola continúa (reintento al final)")
            pending.append((a, r, on, gt, lq, b, s))
        # evalúa el trío de la semilla en cuanto está completo
        if not dry:
            eval_arch_seed(a, s)
    # un reintento para fallos transitorios (p.ej. OOM compartiendo GPU:
    # al final de la cola es probable que la otra arquitectura ya terminara)
    for a, r, on, gt, lq, b, s in pending:
        name = cell_name(a, r, s)
        bsa.log(f"[retry] {name}")
        bsa.train_arm(name, a, {}, dry=dry)
        if not dry:
            eval_arch_seed(a, s)
    if not dry:
        for s in SEEDS_NEW:
            eval_arch_seed(arch, s)
    bsa.log(f"batch matrix-seeds {arch} terminado. Cuando estén las 3 archs: --analyze")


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
        print("Sin datos aún (¿corrieron trainings y evals?)")
        return
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    piv = (df.groupby(["arch", "regime", "metric"])["media"]
             .agg(n_seeds="count", media_seeds="mean", sd_seeds="std").reset_index())
    piv.to_csv(out.with_name("AL_matriz_semillas_resumen.csv"), index=False)
    print("Media ± σ entre semillas por celda×métrica (full-reference):")
    print(piv.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\n→ {out}\n→ {out.with_name('AL_matriz_semillas_resumen.csv')}")
    print("\nSiguiente: Tabla 7 con ±σ + re-correr anova_regimen_arquitectura.py "
          "con el factor semilla; CDC de las celdas nuevas con calcular_cdc_crossarch.py adaptado.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", action="store_true")
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--list", action="store_true")
    g.add_argument("--analyze", action="store_true")
    ap.add_argument("--arch", choices=["rrtn", "rtn", "mamba"],
                    help="obligatorio con --run/--dry-run: qué arquitectura entrena esta cola")
    ap.add_argument("--force", action="store_true",
                    help="arrancar aunque haya otro proceso en la GPU (compartir)")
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
