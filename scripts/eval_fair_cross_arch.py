#!/usr/bin/env python
"""
Evaluación JUSTA de la matriz cross-arquitectura (3 arq × 3 datasets) sobre EXACTAMENTE
los mismos datos que `eval_fair_testset.py` (los de la slide del paper):

  - Full-reference : dataset/fair_testset/{LQ,GT}  (degradación neutral, REDS held-out)
                     -> PSNR, SSIM, LPIPS, DISTS
  - No-reference   : cine real (Nosferatu / Anna Christie / La Edad de Oro)
                     -> MUSIQ, CLIPIQA, NIQE, BRISQUE

Reutiliza las CLASES DE MÉTRICA de eval_fair_testset.py (cómputo idéntico) y los dos
caminos de inferencia ya probados:
  - rrtn  -> VP_code/restore.py  (mismos flags que el fair_eval: temp_len 15, rec 1)
  - rtn/mamba -> VP_code/test.py (config temporal con val apuntando al input)

Salida en metricas/fair_eval/cross_arch/:
  comparison_crossarch.csv/.md         (full-ref)
  comparison_crossarch_noref.csv/.md   (no-ref)
  per_cell_<arch>_<dataset>.csv        (por clip)

Uso:
  python eval_fair_cross_arch.py                 # full matrix, full-ref + no-ref
  python eval_fair_cross_arch.py --no-noref      # solo full-ref
  python eval_fair_cross_arch.py --skip-inference # recalcula métricas reusando inferencias
"""
import argparse
import csv
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import cv2
import torch
import yaml

HERRAMIENTAS = Path(__file__).resolve().parent
sys.path.insert(0, str(HERRAMIENTAS))
PROJECT = HERRAMIENTAS.parent

# Reutilizamos el cómputo de métricas y el indexado del fair_eval original
from eval_fair_testset import (  # noqa: E402
    Metrics, NoRefMetrics, index_restored, mean, latest_checkpoint,
    run_restore, ensure_restore_config, central_frames,
    StrictFullRefError, index_restored_strict, load_strict_fair_manifest,
    require_finite_metrics, sha256_file, strict_mean,
    validate_strict_fair_testset,
)

PY = Path("/home/laura/miniconda3/envs/rrtn/bin/python")
RRTN_REPO = PROJECT / "zRRTN-old-film-restoration"
RTN_REPO = PROJECT / "zBringing-Old-Films-Back-to-Life"
MAMBA_REPO = PROJECT / "zMambaOFR"

FAIR_LQ = PROJECT / "dataset" / "fair_testset" / "LQ"
FAIR_GT = PROJECT / "dataset" / "fair_testset" / "GT"
NOREF_INPUT = Path("/home/laura/CycleGAN/00Databases/escenas_probarRRTN2026")
NOREF_EXCLUDE = "000"

OUT_DIR = PROJECT / "metricas" / "fair_eval" / "cross_arch"

ARCH = {
    "rrtn":  {"repo": RRTN_REPO,  "model_name": "rrtn",       "base_yaml": RRTN_REPO / "configs" / "rrtn_reds_320x180.yaml",        "channels": 1, "normalizing": True},
    "rtn":   {"repo": RTN_REPO,   "model_name": "RNN_Swin_4", "base_yaml": RTN_REPO / "configs" / "RNN_Swin_4.yaml",                "channels": 3, "normalizing": True},
    "mamba": {"repo": MAMBA_REPO, "model_name": "RNN_Swin_4", "base_yaml": MAMBA_REPO / "configs" / "RNN_Swin_4_reds_320x180.yaml", "channels": 3, "normalizing": True},
}

# (arch, dataset_label, experiment_dir).  Checkpoint = el de mayor iteración (modelo final).
# Matriz cross-train EXACTA del eval_all_architectures CSV. Ojo: la celda mamba/MAMBA
# es el modelo nativo (RNN_Swin_4_reds_320x180); no existe un ct_mamba_data_mamba aparte.
# 'REDS(base)' es el baseline RRTN de la slide (rrtn_reds_320x180), ancla de referencia.
CELLS = [
    ("rrtn",  "REDS(base)", RRTN_REPO  / "OUTPUT" / "rrtn_reds_320x180"),
    ("rrtn",  "RRTN",  RRTN_REPO  / "OUTPUT" / "ct_rrtn_data_rrtn_20260527_144043"),
    ("rrtn",  "RTN",   RRTN_REPO  / "OUTPUT" / "ct_rrtn_data_rtn_20260523_092639"),
    ("rrtn",  "MAMBA", RRTN_REPO  / "OUTPUT" / "ct_rrtn_data_mamba_20260523_092639"),
    ("rtn",   "RRTN",  RTN_REPO   / "OUTPUT" / "ct_rtn_data_rrtn_20260523_092939"),
    ("rtn",   "RTN",   RTN_REPO   / "OUTPUT" / "ct_rtn_data_rtn_20260527_081221"),
    ("rtn",   "MAMBA", RTN_REPO   / "OUTPUT" / "ct_rtn_data_mamba_20260524_124505"),
    ("mamba", "RRTN",  MAMBA_REPO / "OUTPUT" / "ct_mamba_data_rrtn_20260524_162802"),
    ("mamba", "RTN",   MAMBA_REPO / "OUTPUT" / "ct_mamba_data_rtn_20260527_080804"),
    ("mamba", "MAMBA", MAMBA_REPO / "OUTPUT" / "RNN_Swin_4_reds_320x180"),
]

TEMP_LEN, STRIDE = 15, 3


def cell_name(arch, dataset):
    return f"{arch}__{dataset}"


def ckpt_iter(p: Path):
    import re
    m = re.search(r"net_G_(\d+)\.pth", p.name)
    return m.group(1) if m else "latest"


@contextmanager
def temp_test_config(repo: Path, exp: str, arch: str, in_dir: Path, gt_dir: Path):
    """Escribe configs/<exp>.yaml para test.py con val -> in_dir/gt_dir y restaura."""
    cfg_path = repo / "configs" / f"{exp}.yaml"
    src = cfg_path if cfg_path.exists() else ARCH[arch]["base_yaml"]
    with open(src) as fh:
        cfg = yaml.safe_load(fh) or {}
    prev = cfg_path.read_bytes() if cfg_path.exists() else None
    cfg["distributed"] = False
    v = cfg.setdefault("datasets", {}).setdefault("val", {})
    v.update({"dataroot_lq": str(in_dir), "dataroot_gt": str(gt_dir),
              "texture_template": ".", "is_train": False, "name": "REDS4",
              "num_frame": TEMP_LEN, "normalizing": ARCH[arch]["normalizing"],
              "channels": ARCH[arch]["channels"]})
    cfg.setdefault("val", {})["val_frame_num"] = TEMP_LEN
    cfg["val"].setdefault("metrics", {"psnr": {"type": "calculate_psnr"}})
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cfg_path, "w") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
    try:
        yield cfg_path
    finally:
        if prev is None:
            cfg_path.unlink(missing_ok=True)
        else:
            cfg_path.write_bytes(prev)


def run_test(
    repo,
    exp,
    arch,
    ckpt,
    in_dir,
    gt_dir,
    save_place,
    log_path,
    *,
    strict_fullref=False,
    config_path=None,
    runtime_provenance=None,
):
    it = ckpt_iter(ckpt)
    cmd = [str(PY), "VP_code/test.py", "--name", exp,
           "--model_name", ARCH[arch]["model_name"], "--which_iter", it,
           "--input_video_url", str(in_dir), "--gt_video_url", str(gt_dir),
           "--temporal_length", str(TEMP_LEN), "--temporal_stride", str(STRIDE),
           "--save_place", str(save_place)]
    if strict_fullref:
        if config_path is None or runtime_provenance is None:
            raise StrictFullRefError("strict RTN inference needs explicit config/provenance")
        cmd.extend(
            [
                "--config_path", str(Path(config_path).resolve()),
                "--model_path", str(Path(ckpt).resolve()),
                "--strict-fullref",
                "--runtime_provenance", str(Path(runtime_provenance).resolve()),
            ]
        )
    with open(log_path, "w") as lh:
        lh.write("cmd: " + shlex.join(cmd) + "\n\n")
        lh.flush()
        if strict_fullref:
            result = subprocess.run(
                cmd,
                cwd=str(repo),
                stdout=lh,
                stderr=subprocess.STDOUT,
                check=False,
            )
            return result.returncode
        with temp_test_config(repo, exp, arch, in_dir, gt_dir):
            return subprocess.call(cmd, cwd=str(repo), stdout=lh, stderr=subprocess.STDOUT)


def infer(
    arch,
    exp,
    ckpt,
    in_dir,
    gt_dir,
    save_place,
    log_path,
    tag,
    *,
    strict_fullref=False,
    runtime_provenance=None,
):
    """Lanza la inferencia adecuada y devuelve el dir raíz de frames restaurados."""
    repo = ARCH[arch]["repo"]
    save_place.mkdir(parents=True, exist_ok=True)
    if arch == "rrtn":
        eval_name = f"{tag}_{exp}"
        ensure_restore_config(repo, eval_name)
        prev = save_place / eval_name
        if prev.exists():
            shutil.rmtree(prev)
        rc = run_restore(repo, str(PY), eval_name, ckpt, in_dir, save_place,
                         TEMP_LEN, STRIDE, 1, log_path)
        root = save_place / eval_name / f"test_results_{TEMP_LEN}_rec1"
    else:
        it = ckpt_iter(ckpt)
        prev = save_place / exp / f"test_results_{TEMP_LEN}_{it}"
        if prev.exists():
            if strict_fullref:
                raise StrictFullRefError(f"refusing existing strict inference root: {prev}")
            shutil.rmtree(prev)
        config_path = repo / "configs" / f"{exp}.yaml"
        if strict_fullref and not config_path.is_file():
            raise StrictFullRefError(f"missing strict config: {config_path}")
        rc = run_test(
            repo,
            exp,
            arch,
            ckpt,
            in_dir,
            gt_dir,
            save_place,
            log_path,
            strict_fullref=strict_fullref,
            config_path=config_path,
            runtime_provenance=runtime_provenance,
        )
        root = save_place / exp / f"test_results_{TEMP_LEN}_{it}"
    return rc, root


def fmt_md_table(rows, cols, header):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def write_csv_atomic(path, fieldnames, rows):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fieldnames})
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_json_atomic(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_text_atomic(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def torch_runtime_flags():
    return {
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cudnn_version": torch.backends.cudnn.version(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_allow_tf32": getattr(torch.backends.cudnn, "allow_tf32", None),
        "cuda_matmul_allow_tf32": getattr(
            torch.backends.cuda.matmul, "allow_tf32", None
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-inference", action="store_true")
    ap.add_argument("--no-noref", action="store_true")
    ap.add_argument("--no-fullref", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--only", default="", help="filtra celdas por subcadena (p.ej. 'mamba')")
    ap.add_argument("--iter", default="", help="fuerza net_G_<iter>.pth en TODAS las celdas (p.ej. 20000) para comparar a misma iteración")
    ap.add_argument("--archs", default="", help="lista exacta de arquitecturas separadas por coma (p.ej. mamba,rtn)")
    ap.add_argument("--eval-frames", type=int, default=0,
                    help="si >0 y la escena tiene MÁS frames, mide solo los N centrales "
                         "(la inferencia usa todos para el contexto temporal)")
    ap.add_argument("--extra-cells", nargs="*", default=[],
                    help="celdas extra 'arch:LABEL:/ruta/experiment_dir' añadidas a la matriz "
                         "(para los brazos de ablación del batch SOTA)")
    ap.add_argument("--out", default="",
                    help="directorio de salida alternativo (default: metricas/fair_eval/cross_arch). "
                         "Usarlo en las ablaciones para NO pisar comparison_crossarch.csv")
    ap.add_argument("--testset", default="",
                    help="raíz de un fair_testset alternativo con LQ/ y GT/ (E7: "
                         "dataset/fair_testset_v2, _v3). Default: dataset/fair_testset")
    ap.add_argument("--noref-input", default="",
                    help="raíz alternativa de escenas de cine real para el no-ref "
                         "(E13: dataset/cine_real_20clips). Default: escenas_probarRRTN2026")
    ap.add_argument(
        "--strict-fullref",
        action="store_true",
        help="fail-closed E19 path: exact frozen fair set and exact frame inventory",
    )
    ap.add_argument(
        "--fair-manifest",
        default="",
        help="frozen fair-testset-v1 JSON required by --strict-fullref",
    )
    ap.add_argument(
        "--expected-labels",
        default="",
        help="comma-separated exact labels required by --strict-fullref",
    )
    args = ap.parse_args()
    global OUT_DIR, FAIR_LQ, FAIR_GT
    if args.testset:
        # resolve(): los repos infieren con cwd propio → la ruta DEBE ser absoluta
        ts = Path(args.testset).resolve()
        FAIR_LQ, FAIR_GT = ts / "LQ", ts / "GT"
        if not FAIR_LQ.is_dir() or not FAIR_GT.is_dir():
            raise SystemExit(f"--testset: no encuentro LQ/ y GT/ bajo {ts}")
    if args.out:
        OUT_DIR = Path(args.out).resolve()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    strict_fair = None
    strict_manifest = None
    strict_runtime_flags_pre = None
    expected_labels = tuple(
        label.strip() for label in args.expected_labels.split(",") if label.strip()
    )
    if args.strict_fullref:
        strict_errors = []
        if args.skip_inference:
            strict_errors.append("--skip-inference is forbidden")
        if not args.no_noref or args.no_fullref:
            strict_errors.append("strict mode requires full-reference only (--no-noref)")
        if args.eval_frames != 0:
            strict_errors.append("--eval-frames must be 0")
        if str(args.iter) != "20000":
            strict_errors.append("--iter must be exactly 20000")
        if not args.out:
            strict_errors.append("an explicit fresh --out is required")
        if not args.fair_manifest:
            strict_errors.append("--fair-manifest is required")
        if len(expected_labels) != 6 or len(set(expected_labels)) != 6:
            strict_errors.append("--expected-labels must contain six unique labels")
        if args.device.startswith("cuda") and not torch.cuda.is_available():
            strict_errors.append("requested CUDA is unavailable; no CPU fallback is allowed")
        if strict_errors:
            raise SystemExit("[strict-fullref] " + "; ".join(strict_errors))
        strict_manifest = load_strict_fair_manifest(Path(args.fair_manifest).resolve())
        strict_fair = validate_strict_fair_testset(FAIR_LQ, FAIR_GT, strict_manifest)
        strict_runtime_flags_pre = torch_runtime_flags()
    dev = (
        args.device
        if args.strict_fullref
        else (args.device if torch.cuda.is_available() else "cpu")
    )
    archs_filter = [a.strip() for a in args.archs.split(",") if a.strip()]

    extra_cells = []
    for spec in args.extra_cells:
        arch, label, expdir = spec.split(":", 2)
        if arch not in ARCH:
            raise SystemExit(f"--extra-cells: arquitectura desconocida '{arch}' (usa rrtn|rtn|mamba)")
        # resolve(): rrtn pasa model_path a restore.py, que corre con cwd=repo;
        # una ruta relativa se buscaría dentro del repo y falla (bug v2_abl rrtn)
        extra_cells.append((arch, label, Path(expdir).resolve()))

    # Resolver checkpoints y descartar celdas sin pesos.
    # Con --iter se usa net_G_<iter>.pth (misma iteración en todas); si no, el mayor iter.
    cells = []
    seen = set()
    for arch, ds, expdir in CELLS + extra_cells:
        if args.only and args.only not in cell_name(arch, ds):
            continue
        if archs_filter and arch not in archs_filter:
            continue
        key = (arch, ds)
        if key in seen:
            if args.strict_fullref:
                raise SystemExit(f"[strict-fullref] duplicate cell: {arch}/{ds}")
            continue
        seen.add(key)
        if args.strict_fullref and (arch != "rtn" or ds not in expected_labels):
            raise SystemExit(f"[strict-fullref] unexpected cell: {arch}/{ds}")
        if args.iter:
            ck = expdir / "models" / f"net_G_{int(args.iter):05d}.pth"
            if not ck.is_file():
                if args.strict_fullref:
                    raise SystemExit(f"[strict-fullref] missing checkpoint: {ck}")
                print(f"[x] sin net_G_{int(args.iter):05d}.pth: {arch}/{ds} ({expdir.name}) — se omite")
                continue
        else:
            ck = latest_checkpoint(expdir / "models")
            if ck is None:
                if args.strict_fullref:
                    raise SystemExit(
                        f"[strict-fullref] missing checkpoint: {expdir / 'models'}"
                    )
                print(f"[x] sin checkpoint: {arch}/{ds} ({expdir.name}) — se omite")
                continue
        cells.append((arch, ds, expdir.name, ck))
    if args.strict_fullref:
        actual_labels = tuple(dataset for arch, dataset, _, _ in cells)
        if actual_labels != expected_labels:
            raise SystemExit(
                f"[strict-fullref] exact label/order mismatch: "
                f"got {actual_labels}, expected {expected_labels}"
            )
    print(f"[i] {len(cells)} celdas a evaluar:")
    for a, d, e, c in cells:
        print(f"    {a:6s} {d:11s} {e}/{c.name}")

    # ---------------- FULL-REFERENCE ----------------
    if not args.no_fullref:
        me = Metrics(dev) if not args.skip_inference or True else None
        gt_index = {}
        for cdir in sorted([p for p in FAIR_GT.iterdir() if p.is_dir()]):
            for f in cdir.glob("*.png"):
                gt_index[(cdir.name, f.stem)] = f
        if args.strict_fullref:
            expected_keys = {tuple(key) for key in strict_fair["expected_keys"]}
            if set(gt_index) != expected_keys:
                raise StrictFullRefError("GT index differs after strict fair validation")
        summ = []
        for arch, ds, exp, ck in cells:
            tag = "cax"
            save_place = OUT_DIR / "inference"
            log_path = OUT_DIR / f"infer_{cell_name(arch, ds)}.log"
            runtime_path = OUT_DIR / f"runtime_{cell_name(arch, ds)}.json"
            if not args.skip_inference:
                print(f"\n[full-ref] {arch}/{ds} ...")
                t0 = time.time()
                rc, root = infer(
                    arch,
                    exp,
                    ck,
                    FAIR_LQ,
                    FAIR_GT,
                    save_place,
                    log_path,
                    tag,
                    strict_fullref=args.strict_fullref,
                    runtime_provenance=runtime_path,
                )
                print(f"   inferencia rc={rc} en {time.time()-t0:.0f}s -> {root}")
                if args.strict_fullref and rc != 0:
                    raise StrictFullRefError(
                        f"inference failed for {arch}/{ds} with rc={rc}; see {log_path}"
                    )
            else:
                it = ckpt_iter(ck)
                root = (save_place / f"cax_{exp}" / f"test_results_{TEMP_LEN}_rec1") if arch == "rrtn" \
                    else (save_place / exp / f"test_results_{TEMP_LEN}_{it}")
            restored = (
                index_restored_strict(root, strict_fair["expected_keys"])
                if args.strict_fullref
                else index_restored(root)
            )
            if not restored:
                if args.strict_fullref:
                    raise StrictFullRefError(f"no strict restored frames in {root}")
                print(f"   [!] sin frames restaurados en {root}")
                continue
            stems_by_clip = {}
            for (clip, fn) in gt_index:
                stems_by_clip.setdefault(clip, []).append(fn)
            keep = {c: central_frames(st, args.eval_frames) for c, st in stems_by_clip.items()}
            per_clip = {}
            per_frame_rows = []
            # Keep the established insertion/iteration order for numerical
            # compatibility; only the emitted audit CSV is sorted afterwards.
            for (clip, fn), gtp in gt_index.items():
                if fn not in keep.get(clip, ()):
                    continue
                op = restored.get((clip, fn))
                if op is None:
                    if args.strict_fullref:
                        raise StrictFullRefError(
                            f"missing strict restored frame {clip}/{fn}"
                        )
                    continue
                oi, gi = cv2.imread(str(op)), cv2.imread(str(gtp))
                if oi is None or gi is None:
                    if args.strict_fullref:
                        raise StrictFullRefError(
                            f"unreadable strict output/GT pair {op}, {gtp}"
                        )
                    continue
                if args.strict_fullref:
                    # Preserve the established numerical path exactly: Metrics.compute
                    # formerly performed this same INTER_AREA resize internally.
                    gi = cv2.resize(
                        gi,
                        (oi.shape[1], oi.shape[0]),
                        interpolation=cv2.INTER_AREA,
                    )
                    frame_metrics = require_finite_metrics(
                        me.compute(oi, gi, allow_resize=False),
                        f"{arch}/{ds}/{clip}/{fn}",
                    )
                    per_frame_rows.append(
                        {
                            "clip": clip,
                            "frame": fn,
                            "output_relpath": op.relative_to(root).as_posix(),
                            "gt_relpath": gtp.relative_to(FAIR_GT).as_posix(),
                            "width": oi.shape[1],
                            "height": oi.shape[0],
                            **frame_metrics,
                        }
                    )
                else:
                    frame_metrics = me.compute(oi, gi)
                per_clip.setdefault(clip, []).append(frame_metrics)
            if not per_clip:
                if args.strict_fullref:
                    raise StrictFullRefError(f"strict cell {arch}/{ds} has no metrics")
                print("   [!] 0 frames apareados con GT")
                continue
            if args.strict_fullref:
                if len(per_frame_rows) != 1680 or set(per_clip) != {
                    f"{index:03d}" for index in range(20)
                }:
                    raise StrictFullRefError(
                        f"strict metric inventory mismatch for {arch}/{ds}: "
                        f"clips={len(per_clip)}, frames={len(per_frame_rows)}"
                    )
                cm = {
                    clip: {
                        metric: strict_mean(
                            [row[metric] for row in rows],
                            f"{arch}/{ds}/{clip}/{metric}",
                        )
                        for metric in ("PSNR", "SSIM", "LPIPS", "DISTS")
                    }
                    for clip, rows in per_clip.items()
                }
                ov = {
                    metric: strict_mean(
                        [value[metric] for value in cm.values()],
                        f"{arch}/{ds}/{metric}",
                    )
                    for metric in ("PSNR", "SSIM", "LPIPS", "DISTS")
                }
                write_csv_atomic(
                    OUT_DIR / f"per_frame_{cell_name(arch, ds)}.csv",
                    [
                        "clip",
                        "frame",
                        "output_relpath",
                        "gt_relpath",
                        "width",
                        "height",
                        "PSNR",
                        "SSIM",
                        "LPIPS",
                        "DISTS",
                    ],
                    sorted(
                        per_frame_rows,
                        key=lambda row: (row["clip"], row["frame"]),
                    ),
                )
                if not runtime_path.is_file():
                    raise StrictFullRefError(
                        f"missing strict runtime provenance: {runtime_path}"
                    )
                try:
                    runtime = json.loads(runtime_path.read_text())
                except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                    raise StrictFullRefError(
                        f"invalid strict runtime provenance {runtime_path}: {exc}"
                    ) from exc
                if (
                    runtime.get("schema") != "rtn-strict-fullref-runtime-v1"
                    or runtime.get("inventory") != {
                        "n_clips": 20,
                        "n_frames": 1680,
                    }
                    or runtime.get("checkpoint", {}).get("sha256") != sha256_file(ck)
                ):
                    raise StrictFullRefError(
                        f"runtime provenance contract failed: {runtime_path}"
                    )
            else:
                cm = {c: {k: mean([r[k] for r in rs]) for k in ("PSNR", "SSIM", "LPIPS", "DISTS")}
                      for c, rs in per_clip.items()}
                ov = {k: mean([v[k] for v in cm.values()]) for k in ("PSNR", "SSIM", "LPIPS", "DISTS")}
            ov.update({"arch": arch, "dataset": ds, "n_clips": len(cm),
                       "n_frames": sum(len(v) for v in per_clip.values())})
            summ.append(ov)
            print(f"   {arch}/{ds}: PSNR={ov['PSNR']:.3f} SSIM={ov['SSIM']:.4f} "
                  f"LPIPS={ov['LPIPS']:.4f} DISTS={ov['DISTS']:.4f} (n={ov['n_frames']})")
            if args.strict_fullref:
                write_csv_atomic(
                    OUT_DIR / f"per_cell_{cell_name(arch, ds)}.csv",
                    ["clip", "PSNR", "SSIM", "LPIPS", "DISTS"],
                    [
                        {"clip": clip, **values}
                        for clip, values in sorted(cm.items())
                    ],
                )
            else:
                with open(OUT_DIR / f"per_cell_{cell_name(arch, ds)}.csv", "w", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow(["clip", "PSNR", "SSIM", "LPIPS", "DISTS"])
                    for c, v in sorted(cm.items()):
                        w.writerow([c, v["PSNR"], v["SSIM"], v["LPIPS"], v["DISTS"]])
        if summ:
            comparison_rows = [
                {
                    "arch": s["arch"],
                    "dataset": s["dataset"],
                    "PSNR": f"{s['PSNR']:.4f}",
                    "SSIM": f"{s['SSIM']:.4f}",
                    "LPIPS": f"{s['LPIPS']:.4f}",
                    "DISTS": f"{s['DISTS']:.4f}",
                    "n_clips": s["n_clips"],
                    "n_frames": s["n_frames"],
                }
                for s in summ
            ]
            if args.strict_fullref:
                if (
                    len(summ) != 6
                    or tuple(row["dataset"] for row in summ) != expected_labels
                    or any(
                        row["arch"] != "rtn"
                        or row["n_clips"] != 20
                        or row["n_frames"] != 1680
                        or any(
                            not math.isfinite(float(row[metric]))
                            for metric in ("PSNR", "SSIM", "LPIPS", "DISTS")
                        )
                        for row in summ
                    )
                ):
                    raise StrictFullRefError("strict six-cell summary contract failed")
                write_csv_atomic(
                    OUT_DIR / "comparison_crossarch.csv",
                    [
                        "arch",
                        "dataset",
                        "PSNR",
                        "SSIM",
                        "LPIPS",
                        "DISTS",
                        "n_clips",
                        "n_frames",
                    ],
                    comparison_rows,
                )
            else:
                with open(OUT_DIR / "comparison_crossarch.csv", "w", newline="") as fh:
                    w = csv.DictWriter(
                        fh,
                        fieldnames=[
                            "arch",
                            "dataset",
                            "PSNR",
                            "SSIM",
                            "LPIPS",
                            "DISTS",
                            "n_clips",
                            "n_frames",
                        ],
                    )
                    w.writeheader()
                    w.writerows(comparison_rows)
            rows = [{"cell": f"{s['arch']} / {s['dataset']}", "PSNR↑": f"{s['PSNR']:.3f}",
                     "SSIM↑": f"{s['SSIM']:.4f}", "LPIPS↓": f"{s['LPIPS']:.4f}",
                     "DISTS↓": f"{s['DISTS']:.4f}"} for s in summ]
            md = "# Cross-arquitectura — FULL-REFERENCE (fair_testset, degradación neutral)\n\n"
            md += "Mismo set y mismas métricas que la tabla de la slide. PSNR↑ SSIM↑ · LPIPS↓ DISTS↓.\n\n"
            md += fmt_md_table(rows, ["cell", "PSNR↑", "SSIM↑", "LPIPS↓", "DISTS↓"],
                               ["arch / dataset", "PSNR↑", "SSIM↑", "LPIPS↓", "DISTS↓"]) + "\n"
            if args.strict_fullref:
                write_text_atomic(OUT_DIR / "comparison_crossarch.md", md)
            else:
                (OUT_DIR / "comparison_crossarch.md").write_text(md)
            print(f"\n[ok] full-ref -> {OUT_DIR/'comparison_crossarch.md'}")
            if args.strict_fullref:
                strict_fair_post = validate_strict_fair_testset(
                    FAIR_LQ, FAIR_GT, strict_manifest
                )
                if strict_fair_post != strict_fair:
                    raise StrictFullRefError(
                        "fair_testset changed during strict evaluation"
                    )
                strict_runtime_flags_post = torch_runtime_flags()
                if strict_runtime_flags_post != strict_runtime_flags_pre:
                    raise StrictFullRefError(
                        "CUDA/cuDNN/TF32 flags changed during strict evaluation"
                    )
                write_json_atomic(
                    OUT_DIR / "strict_crossarch_provenance.json",
                    {
                        "schema": "crossarch-strict-fullref-v1",
                        "fair_manifest": {
                            "path": str(Path(args.fair_manifest).resolve()),
                            "sha256": sha256_file(
                                Path(args.fair_manifest).resolve()
                            ),
                        },
                        "fair_preflight": strict_fair,
                        "fair_postflight": strict_fair_post,
                        "fair_inputs_unchanged": True,
                        "labels": list(expected_labels),
                        "n_cells": 6,
                        "n_clips_per_cell": 20,
                        "n_frames_per_cell": 1680,
                        "reference_resize": {
                            "target": "GT",
                            "interpolation": "cv2.INTER_AREA",
                            "semantics": "same_as_legacy_Metrics.compute",
                        },
                        "runtime_flags_policy": (
                            "record existing CUDA/cuDNN/TF32 flags; do not alter"
                        ),
                        "runtime_flags_pre": strict_runtime_flags_pre,
                        "runtime_flags_post": strict_runtime_flags_post,
                    },
                )
        elif args.strict_fullref:
            raise StrictFullRefError("strict evaluation produced no cell summaries")

    # ---------------- NO-REFERENCE ----------------
    if not args.no_noref:
        noref_input = Path(args.noref_input).resolve() if args.noref_input else NOREF_INPUT
        nr = NoRefMetrics(dev)
        labels = [l for l in NoRefMetrics.DIRECTION if l in nr.metrics]
        summ = []
        for arch, ds, exp, ck in cells:
            save_place = OUT_DIR / "inference_noref"
            log_path = OUT_DIR / f"infer_noref_{cell_name(arch, ds)}.log"
            if not args.skip_inference:
                print(f"\n[no-ref] {arch}/{ds} ...")
                t0 = time.time()
                rc, root = infer(arch, exp, ck, noref_input, noref_input, save_place,
                                 log_path, "caxnr")
                print(f"   inferencia rc={rc} en {time.time()-t0:.0f}s")
            else:
                it = ckpt_iter(ck)
                root = (save_place / f"caxnr_{exp}" / f"test_results_{TEMP_LEN}_rec1") if arch == "rrtn" \
                    else (save_place / exp / f"test_results_{TEMP_LEN}_{it}")
            restored = index_restored(root)
            restored = {k: v for k, v in restored.items() if not k[0].startswith(NOREF_EXCLUDE)}
            if not restored:
                print(f"   [!] sin frames restaurados en {root}")
                continue
            stems_by_scene = {}
            for (clip, fn) in restored:
                stems_by_scene.setdefault(clip, []).append(fn)
            keep = {c: central_frames(st, args.eval_frames) for c, st in stems_by_scene.items()}
            per_clip = {}
            for (clip, fn), p in restored.items():
                if fn not in keep.get(clip, ()):
                    continue
                img = cv2.imread(str(p))
                if img is None:
                    continue
                per_clip.setdefault(clip, []).append(nr.compute(img))
            cm = {c: {k: mean([r.get(k) for r in rs]) for k in labels} for c, rs in per_clip.items()}
            # per-escena para tests pareados por clip (E13; agregado por clip = anti-pseudorreplicación)
            with open(OUT_DIR / f"per_scene_noref_{cell_name(arch, ds)}.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["clip"] + labels)
                for c in sorted(cm):
                    w.writerow([c] + [f"{cm[c][k]:.6f}" for k in labels])
            ov = {k: mean([v[k] for v in cm.values()]) for k in labels}
            ov.update({"arch": arch, "dataset": ds, "n_clips": len(cm),
                       "n_frames": sum(len(v) for v in per_clip.values())})
            summ.append(ov)
            print(f"   {arch}/{ds}: " + " ".join(f"{k}={ov[k]:.3f}" for k in labels))
        if summ:
            with open(OUT_DIR / "comparison_crossarch_noref.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["arch", "dataset"] + labels + ["n_clips", "n_frames"])
                for s in summ:
                    w.writerow([s["arch"], s["dataset"]] + [f"{s[k]:.4f}" for k in labels]
                               + [s["n_clips"], s["n_frames"]])
            arrows = {"MUSIQ": "↑", "CLIPIQA": "↑", "NIQE": "↓", "BRISQUE": "↓"}
            head = ["arch / dataset"] + [f"{l}{arrows.get(l,'')}" for l in labels]
            rows = [{"cell": f"{s['arch']} / {s['dataset']}", **{l: f"{s[l]:.3f}" for l in labels}}
                    for s in summ]
            cols = ["cell"] + labels
            md = "# Cross-arquitectura — NO-REFERENCE (cine real)\n\n"
            md += "Mismo set y métricas que la slide. MUSIQ/CLIPIQA↑ · NIQE/BRISQUE↓.\n\n"
            md += fmt_md_table(rows, cols, head) + "\n"
            (OUT_DIR / "comparison_crossarch_noref.md").write_text(md)
            print(f"\n[ok] no-ref -> {OUT_DIR/'comparison_crossarch_noref.md'}")


if __name__ == "__main__":
    main()
