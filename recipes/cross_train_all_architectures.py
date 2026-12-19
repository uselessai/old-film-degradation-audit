#!/usr/bin/env python3
"""
cross_train_all_architectures.py

3×3 matrix = 9 trainings: each architecture × each degradation dataset.

  For each arch_train ∈ {rrtn, rtn, mamba}:
    × arch_data=arch_train  → ONLINE mode:   GT=clean REDS, the arch generates its LQ
                                              in the dataloader (texture_template=noise_data).
    × arch_data≠arch_train  → OFFLINE mode:  LQ precomputed by the native pipeline
                                              of arch_data (texture_template=noise_data).
                                              Note: RTN/MAMBA ignore use_precomputed_lq and
                                              apply online degradation anyway.

Precomputed datasets (offline, one per arch):
  rrtn  - degradation_video_list_4  of zRRTN-old-film-restoration
  rtn   - degradation_video_list_4  of zBringing-Old-Films-Back-to-Life
  mamba - degradation_video_list_5(degree=1) of zMambaOFR

When the time limit is reached, the best checkpoint of each of the 9 models
is evaluated and saved to eval_all_architectures_results.csv.

Usage:
  cd <PROJECT_ROOT>/herramientas
  python cross_train_all_architectures.py --time-limit 6
  python cross_train_all_architectures.py --time-limit 2 --only-archs rrtn mamba
  python cross_train_all_architectures.py --time-limit 6 --skip-datagen
  python cross_train_all_architectures.py --time-limit 6 --data-dir /existing/path
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml
from PIL import Image

# ─────────────────────────────────────────────────────────────────────────────
# Base paths
# ─────────────────────────────────────────────────────────────────────────────

PROJECT_ROOT     = Path("<PROJECT_ROOT>")
RRTN_REPO        = PROJECT_ROOT / "zRRTN-old-film-restoration"
RTN_REPO         = PROJECT_ROOT / "zBringing-Old-Films-Back-to-Life"
MAMBA_REPO       = PROJECT_ROOT / "zMambaOFR"
HERRAMIENTAS_DIR = PROJECT_ROOT / "herramientas"
METRICS_DIR      = PROJECT_ROOT / "metricas"
REDS_TRAIN       = Path("<DATA_ROOT>/REDS/COMPARACION/ORIGINALES/train")
REDS_VAL         = Path("<DATA_ROOT>/REDS/COMPARACION/ORIGINALES/val")
BENCHMARK_INPUT  = Path("<DATA_ROOT>/escenas_probarRRTN2026")
BENCHMARK_GT     = Path("<DATA_ROOT>/escenas_probarRRTN2026GT")
NOISE_DATA       = MAMBA_REPO / "noise_data"
PYTHON_EXEC      = "<HOME>/miniconda3/envs/rrtn/bin/python"
OUTPUT_CSV       = METRICS_DIR / "eval_all_architectures_results.csv"

sys.path.insert(0, str(HERRAMIENTAS_DIR))
sys.path.insert(0, str(RRTN_REPO))
sys.path.insert(0, str(MAMBA_REPO))

# ─────────────────────────────────────────────────────────────────────────────
# Architecture configuration
# ─────────────────────────────────────────────────────────────────────────────

ARCH_CONFIGS: Dict[str, Dict] = {
    "rrtn": {
        "repo":       RRTN_REPO,
        "model_name": "rrtn",
        "disc_name":  "discriminator_v2",
        "base_yaml":  RRTN_REPO / "configs" / "rrtn_reds_320x180.yaml",
        "flow_path":  str(RRTN_REPO / "pretrained_models" / "raft-sintel.pth"),
        "num_frame":  5,
        "gt_size":    [128, 128],
        "batch_size": 4,
        "channels":   1,
        "normalizing": True,
    },
    "rtn": {
        "repo":       RTN_REPO,
        "model_name": "RNN_Swin_4",
        "disc_name":  "discriminator",
        "base_yaml":  RTN_REPO / "configs" / "RNN_Swin_4.yaml",
        "flow_path":  str(RTN_REPO / "pretrained_models" / "raft-sintel.pth"),
        "num_frame":  7,
        "gt_size":    [128, 128],
        "batch_size": 2,
        "channels":   3,
        "normalizing": True,
    },
    "mamba": {
        "repo":       MAMBA_REPO,
        "model_name": "RNN_Swin_4",
        "disc_name":  "discriminator",
        "base_yaml":  MAMBA_REPO / "configs" / "RNN_Swin_4_reds_320x180.yaml",
        "flow_path":  str(MAMBA_REPO / "pretrained_models" / "raft-sintel.pth"),
        "num_frame":  5,
        "gt_size":    [128, 128],
        "batch_size": 1,   # reduced from 3: Mamba uses ~27GB with batch=3, OOM in parallel
        "channels":   3,
        "normalizing": True,
    },
}

# Native data-generation pipeline per architecture.
# Each arch generates its own precomputed dataset (to train the other archs).
# When an arch trains on its OWN data it uses online mode (not this dict).
ARCH_DATAGEN: Dict[str, Dict] = {
    "rrtn":  {"source_name": "rrtn_v4",        "degree": None},  # list_4 of zRRTN
    "rtn":   {"source_name": "rtn_v4",          "degree": None},  # list_4 of zBringing-Old-Films
    "mamba": {"source_name": "mamba_v5_medium", "degree": 1},     # list_5(deg=1) of zMambaOFR
}

# E10: with CROSS_MAMBA_SOURCE=v4 the precomputed mamba dataset is generated with
# its degradation_video_list_4 (the one its native training actually runs), not with
# the dormant _5. Without the variable: EXACTLY the inherited behaviour.
if os.environ.get("CROSS_MAMBA_SOURCE", "").lower() == "v4":
    ARCH_DATAGEN["mamba"] = {"source_name": "mamba_v4", "degree": None}

# Metrics and weights for composite_score
METRIC_NAMES = [
    "PSNR", "SSIM", "LPIPS", "LPIPS_temp", "BRISQUE", "NIQE",
    "entropy_mean", "flicker_index", "cdc_index",
    "js_vs_real_histogram", "kl_to_real_histogram", "niqe_std",
]
HIGHER_IS_BETTER = {"PSNR", "SSIM", "entropy_mean"}
COMPOSITE_WEIGHTS = {
    "SSIM":                  0.20,
    "LPIPS":                 0.18,
    "PSNR":                  0.15,
    "LPIPS_temp":            0.12,
    "NIQE":                  0.10,
    "BRISQUE":               0.08,
    "flicker_index":         0.07,
    "cdc_index":             0.05,
    "entropy_mean":          0.03,
    "js_vs_real_histogram":  0.01,
    "kl_to_real_histogram":  0.01,
}

CSV_FIELDNAMES = [
    "rank", "arch", "dataset", "experiment_name", "checkpoint_path",
    "data_sources", "training_iters",
] + METRIC_NAMES + ["composite_score"]


# ─────────────────────────────────────────────────────────────────────────────
# Utilidades
# ─────────────────────────────────────────────────────────────────────────────

def _ts() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def _ensure(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _load_yaml(path: Path) -> Dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def _dump_yaml(path: Path, data: Dict) -> None:
    _ensure(path.parent)
    with open(path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True)


def _latest_checkpoint(models_dir: Path) -> Optional[Path]:
    """Return the most recent checkpoint (highest iteration)."""
    candidates = sorted(models_dir.glob("net_G_*.pth"))
    return candidates[-1] if candidates else None


# ─────────────────────────────────────────────────────────────────────────────
# Optical-flow model preparation
# ─────────────────────────────────────────────────────────────────────────────

def prepare_flow_models() -> Dict[str, bool]:
    """Check that RAFT is available in each repo. Modifies nothing.

    The training script (main_gan.py / raft_flow.py) looks for
    'pretrained_models/raft-sintel.pth' relative to the repo's cwd.
    If it is missing, training fails when loading the flow model.

    Returns a dict {arch_name: ok} so that the orchestrator can skip
    architectures without an available flow model.
    """
    rrtn_raft = RRTN_REPO / "pretrained_models" / "raft-sintel.pth"
    if not rrtn_raft.exists():
        raise FileNotFoundError(
            f"RAFT model missing for RRTN: {rrtn_raft}\n"
            f"Download it as described in {RRTN_REPO}/README.md → pretrained_models/"
        )

    flow_ok: Dict[str, bool] = {"rrtn": True}
    for arch_name in ("rtn", "mamba"):
        repo = ARCH_CONFIGS[arch_name]["repo"]
        target = repo / "pretrained_models" / "raft-sintel.pth"
        if target.exists():
            flow_ok[arch_name] = True
        else:
            flow_ok[arch_name] = False
            print(
                f"[flow] WARNING: {arch_name} has no {target}\n"
                f"  To enable it, run outside this script:\n"
                f"    mkdir -p {repo}/pretrained_models\n"
                f"    ln -s {rrtn_raft} {target}"
            )
    return flow_ok


# ─────────────────────────────────────────────────────────────────────────────
# Data generation
# ─────────────────────────────────────────────────────────────────────────────

def _get_reds_scenes(split: str = "train") -> List[Path]:
    root = REDS_TRAIN if split == "train" else REDS_VAL
    return sorted([p for p in root.iterdir() if p.is_dir()])


def _load_frames_bgr(scene_dir: Path, max_frames: int = 100) -> List[np.ndarray]:
    frames = []
    for fpath in sorted(scene_dir.iterdir())[:max_frames]:
        img = cv2.imread(str(fpath))
        if img is not None:
            frames.append(img.astype(np.float32) / 255.0)
    return frames


def _load_util_module(mod_name: str, util_path: Path, repo_root: Path):
    """Load util.py as part of a synthetic package so that its relative imports work.

    util.py uses 'from .blend_modes import *' and similar, which require __package__.
    We create an in-memory package pointing at the Data_Degradation directory so
    that Python resolves the relative imports without touching any file of the repo.
    """
    import importlib.util as ilu
    import types

    data_deg_dir = util_path.parent
    pkg_name = f"{mod_name}_pkg"

    # Register the synthetic package if it does not exist yet
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(data_deg_dir)]   # lets Python look for submodules here
        pkg.__package__ = pkg_name
        sys.modules[pkg_name] = pkg

    # Add the repo to the path for the module's other absolute imports
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    full_mod_name = f"{pkg_name}.util"
    if full_mod_name in sys.modules:
        return sys.modules[full_mod_name]

    spec = ilu.spec_from_file_location(
        full_mod_name,
        str(util_path),
        submodule_search_locations=[str(data_deg_dir)],
    )
    mod = ilu.module_from_spec(spec)
    mod.__package__ = pkg_name          # key: makes 'from .X' resolve to pkg_name.X
    sys.modules[full_mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _import_degradation_fn(source_name: str):
    """Import the right degradation function, avoiding module clashes.

    source_name → (fn_v4, fn_v5):
      rrtn_v4         → (list_4 of RRTN,  None)
      rtn_v4          → (list_4 of RTN,   None)  falls back to RRTN if missing
      mamba_v5_medium → (list_4 of Mamba, list_5 of Mamba)
    """
    if source_name == "rrtn_v4":
        util_path = RRTN_REPO / "VP_code" / "data" / "Data_Degradation" / "util.py"
        mod = _load_util_module("rrtn_dgrad", util_path, RRTN_REPO)
        return mod.degradation_video_list_4, None

    if source_name == "rtn_v4":
        util_path = RTN_REPO / "VP_code" / "data" / "Data_Degradation" / "util.py"
        if not util_path.exists():
            util_path = RRTN_REPO / "VP_code" / "data" / "Data_Degradation" / "util.py"
            mod = _load_util_module("rrtn_dgrad", util_path, RRTN_REPO)
        else:
            mod = _load_util_module("rtn_dgrad", util_path, RTN_REPO)
        return mod.degradation_video_list_4, None

    # mamba_v5_* (y cualquier otra fuente mamba)
    util_path = MAMBA_REPO / "VP_code" / "data" / "Data_Degradation" / "util.py"
    mod = _load_util_module("mamba_dgrad", util_path, MAMBA_REPO)
    return mod.degradation_video_list_4, mod.degradation_video_list_5


def generate_source_dataset(
    source_name: str,
    degree: Optional[int],
    clean_scenes: List[Path],
    output_gt: Path,
    output_lq: Path,
    max_frames_per_scene: int = 100,
) -> List[str]:
    """Generate GT+LQ for every scene with the given degradation source.
    Returns the list of generated scene names."""

    fn_v4, fn_v5 = _import_degradation_fn(source_name)

    scene_names = []
    for scene_path in clean_scenes:
        scene_id = scene_path.name
        out_scene_name = f"{source_name}_{scene_id}"
        gt_scene_dir = _ensure(output_gt / out_scene_name)
        lq_scene_dir = _ensure(output_lq / out_scene_name)

        # Check whether it already exists with all the right frames
        expected = min(len(list(scene_path.glob("*.png"))), max_frames_per_scene)
        gt_ok = len(list(gt_scene_dir.glob("*.png"))) >= expected
        lq_ok = len(list(lq_scene_dir.glob("*.png"))) >= expected
        if gt_ok and lq_ok:
            scene_names.append(out_scene_name)
            continue
        # If it is incomplete, clean it and regenerate
        for f in gt_scene_dir.glob("*.png"): f.unlink()
        for f in lq_scene_dir.glob("*.png"): f.unlink()
        frames = _load_frames_bgr(scene_path, max_frames_per_scene)
        if not frames:
            print(f"  [datagen] No frames in {scene_path}, skipping.")
            continue

        print(f"  [datagen] Generating {out_scene_name} ({len(frames)} frames, source={source_name})...")

        try:
            if degree is None:
                # fn_v4 returns frames in [0,1]
                degraded, gt_list = fn_v4(
                    frames, texture_url=str(NOISE_DATA)
                )
                output_scale = 255.0
            else:
                # fn_v5 returns frames already in [0,255] (it multiplies by 255 internally)
                degraded, gt_list = fn_v5(
                    frames, degree=degree, texture_url=str(NOISE_DATA)
                )
                output_scale = 1.0
        except Exception as e:
            print(f"  [datagen] ERROR in {out_scene_name}: {e}")
            continue

        for idx, (gt_frame, lq_frame) in enumerate(zip(gt_list, degraded)):
            frame_name = f"{idx:08d}.png"
            gt_uint8  = np.clip(gt_frame  * output_scale, 0, 255).astype(np.uint8)
            lq_uint8  = np.clip(lq_frame  * output_scale, 0, 255).astype(np.uint8)
            cv2.imwrite(str(gt_scene_dir / frame_name), gt_uint8)
            cv2.imwrite(str(lq_scene_dir / frame_name), lq_uint8)

        scene_names.append(out_scene_name)

    return scene_names


def generate_per_arch_datasets(
    cross_data_dir: Path,
    archs: List[str],
    max_scenes_per_arch: Optional[int] = None,
    splits: Optional[List[str]] = None,
) -> Dict[str, Tuple[Path, Path]]:
    """Generate an independent GT+LQ dataset per architecture with its native pipeline.

    Layout on disk:
      cross_data_dir/{arch}/GT/{split}/{source_name}_{scene_id}/
      cross_data_dir/{arch}/LQ/{split}/{source_name}_{scene_id}/

    Devuelve {arch_name: (gt_train_root, lq_train_root)}.
    """
    splits = splits or ["train"]

    arch_datasets: Dict[str, Tuple[Path, Path]] = {}
    for arch_name in archs:
        cfg = ARCH_DATAGEN[arch_name]
        source_name = cfg["source_name"]
        degree = cfg["degree"]

        for split in splits:
            all_scenes = _get_reds_scenes(split)
            print(f"[datagen] REDS {split} scenes available: {len(all_scenes)}")

            arch_dir = cross_data_dir / arch_name
            gt_root = _ensure(arch_dir / "GT" / split)
            lq_root = _ensure(arch_dir / "LQ" / split)

            scenes_to_use = all_scenes[:max_scenes_per_arch] if max_scenes_per_arch else all_scenes
            print(f"\n[datagen] Arch '{arch_name}' [{split}] → {len(scenes_to_use)} scenes "
                  f"(source={source_name}, degree={degree})")

            generated = generate_source_dataset(
                source_name=source_name,
                degree=degree,
                clean_scenes=scenes_to_use,
                output_gt=gt_root,
                output_lq=lq_root,
            )
            print(f"  → {len(generated)} scenes  |  GT: {gt_root}")

        arch_datasets[arch_name] = (
            cross_data_dir / arch_name / "GT" / "train",
            cross_data_dir / arch_name / "LQ" / "train",
        )

    return arch_datasets


# ─────────────────────────────────────────────────────────────────────────────
# Building the training configs
# ─────────────────────────────────────────────────────────────────────────────

def build_training_config(
    arch_name: str,
    experiment_name: str,
    gt_train_root: Path,
    lq_train_root: Path,
    max_iters: int,
    save_freq: int = 5000,
    online_degradation: bool = False,
    gt_val_root: Optional[Path] = None,
    lq_val_root: Optional[Path] = None,
) -> Path:
    """Write the training YAML for the given architecture and data.

    online_degradation=True  → GT/LQ train = REDS_TRAIN, val = REDS_VAL (LQ==GT).
    online_degradation=False → GT/LQ train = precomputed, val = precomputed if
        gt_val_root/lq_val_root exist, otherwise falls back to REDS_VAL.
    """
    arch = ARCH_CONFIGS[arch_name]
    repo = arch["repo"]
    base_cfg = _load_yaml(arch["base_yaml"])

    # Train: only paths and texture_template
    tr = base_cfg.setdefault("datasets", {}).setdefault("train", {})
    tr["dataroot_gt"] = str(gt_train_root)
    tr["dataroot_lq"] = str(gt_train_root) if online_degradation else str(lq_train_root)
    tr["texture_template"] = str(NOISE_DATA)
    tr["use_precomputed_lq_in_train"] = not online_degradation

    # Val: only paths
    vl = base_cfg["datasets"].setdefault("val", {})
    use_external_val = (
        not online_degradation
        and gt_val_root is not None and lq_val_root is not None
        and gt_val_root.exists() and lq_val_root.exists()
    )
    vl["dataroot_gt"] = str(gt_val_root  if use_external_val else REDS_VAL)
    vl["dataroot_lq"] = str(lq_val_root  if use_external_val else REDS_VAL)

    # Clamp gt_size: the RTN base yaml uses 256 but all the data (REDS and cross-data)
    # are 180×320 → 256 > 180 → randrange crash. Always applied.
    tr_gs = tr.get("gt_size")
    if tr_gs and (tr_gs[0] > 128 or tr_gs[1] > 128):
        tr["gt_size"] = [128, 128]

    # Trainer: max_iters y save_freq
    base_cfg.setdefault("trainer", {})["max_iters"] = max_iters
    base_cfg.setdefault("logger", {})["save_checkpoint_freq"] = float(save_freq)
    base_cfg.setdefault("val", {})["val_freq"] = max(save_freq, 5000.0)
    base_cfg["distributed"] = False
    # Disable early_stop (it has raise_error=True in some base YAMLs)
    early = base_cfg.get("trainer", {}).get("early_stop_vs_target_log", {})
    if early:
        early["enabled"] = False
        early["raise_error"] = False

    config_path = repo / "configs" / f"{experiment_name}.yaml"
    _dump_yaml(config_path, base_cfg)
    print(f"[config] Config escrita: {config_path}")
    return config_path


# ─────────────────────────────────────────────────────────────────────────────
# Training with a time limit
# ─────────────────────────────────────────────────────────────────────────────

def run_timed_training(
    arch_name: str,
    experiment_name: str,
    time_budget_secs: float,
    flow_path: Optional[str] = None,
    extra_args: Optional[List[str]] = None,
) -> Optional[Path]:
    """Train one architecture for time_budget_secs.

    Returns the best checkpoint found (or None on failure).
    """
    arch = ARCH_CONFIGS[arch_name]
    repo = arch["repo"]
    exp_dir = repo / "OUTPUT" / experiment_name
    models_dir = exp_dir / "models"

    log_path = METRICS_DIR / "cross_train_logs" / f"{experiment_name}.log"
    _ensure(log_path.parent)

    cmd = [
        PYTHON_EXEC,
        "VP_code/main_gan.py",
        "--name", experiment_name,
        "--model_name", arch["model_name"],
        "--discriminator_name", arch["disc_name"],
        "--gpus", "1",
    ]
    if flow_path or arch.get("flow_path"):
        cmd += ["--flow_path", flow_path or arch["flow_path"]]
    if extra_args:
        cmd += extra_args

    env = {**os.environ, "MKL_THREADING_LAYER": "GNU", "CUDA_VISIBLE_DEVICES": "0"}

    print(f"\n[train:{arch_name}] Iniciando '{experiment_name}' (budget={time_budget_secs/3600:.1f}h)")
    print(f"  cmd: {' '.join(cmd)}")

    t_start = time.time()
    with open(log_path, "a") as log_fh:
        proc = subprocess.Popen(
            cmd,
            cwd=str(repo),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            env=env,
        )

    try:
        while True:
            elapsed = time.time() - t_start
            if elapsed >= time_budget_secs:
                print(f"[train:{arch_name}] Time limit reached ({elapsed/3600:.2f}h), stopping...")
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                break
            if proc.poll() is not None:
                print(f"[train:{arch_name}] Process ended (returncode={proc.returncode})")
                break
            time.sleep(10)
    except KeyboardInterrupt:
        print(f"[train:{arch_name}] Interrupted from the keyboard.")
        proc.terminate()
        proc.wait()

    elapsed_total = time.time() - t_start
    print(f"[train:{arch_name}] Total time: {elapsed_total/60:.1f} min")

    best_ckpt = _latest_checkpoint(models_dir)
    if best_ckpt:
        print(f"[train:{arch_name}] Best checkpoint: {best_ckpt.name}")
    else:
        print(f"[train:{arch_name}] ⚠ No checkpoint found in {models_dir}")
    return best_ckpt


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def _build_eval_config_rrtn(experiment_name: str) -> Path:
    """Config for restore.py: val points at the real benchmark."""
    repo = RRTN_REPO
    arch = ARCH_CONFIGS["rrtn"]
    base_cfg = _load_yaml(arch["base_yaml"])

    base_cfg["distributed"] = False
    vl = base_cfg["datasets"]["val"]
    vl["dataroot_gt"] = str(BENCHMARK_INPUT)
    vl["dataroot_lq"] = str(BENCHMARK_INPUT)
    vl["texture_template"] = "."
    if "channels" in arch:
        vl["channels"] = arch["channels"]

    config_path = repo / "configs" / f"{experiment_name}.yaml"
    if not config_path.exists():
        _dump_yaml(config_path, base_cfg)
    return config_path


def _build_eval_config_rtn_mamba(arch_name: str, experiment_name: str) -> Path:
    """Config for test.py: val points at the real benchmark."""
    arch = ARCH_CONFIGS[arch_name]
    repo = arch["repo"]
    base_cfg = _load_yaml(arch["base_yaml"])

    base_cfg["distributed"] = False
    vl = base_cfg["datasets"]["val"]
    vl["dataroot_gt"] = str(BENCHMARK_INPUT)
    vl["dataroot_lq"] = str(BENCHMARK_INPUT)
    vl["texture_template"] = "."
    vl["is_train"] = False
    vl["num_frame"] = 15
    vl["normalizing"] = arch["normalizing"]
    if "channels" in arch:
        vl["channels"] = arch["channels"]

    # Add a val section with metrics so that test.py computes PSNR/SSIM
    base_cfg.setdefault("val", {})["val_frame_num"] = 15
    base_cfg["datasets"]["val"]["name"] = "REDS4"

    config_path = repo / "configs" / f"{experiment_name}.yaml"
    _dump_yaml(config_path, base_cfg)
    return config_path


def run_inference_rrtn(
    experiment_name: str,
    checkpoint_path: Path,
) -> Optional[Path]:
    """Run RRTN's restore.py to produce restored frames.
    Returns the results directory, or None on failure."""
    repo = RRTN_REPO
    arch = ARCH_CONFIGS["rrtn"]
    iter_num = checkpoint_path.stem.split("_")[-1]
    results_dir = repo / "OUTPUT" / experiment_name / f"test_results_15_rec1"

    _build_eval_config_rrtn(experiment_name)
    log_path = METRICS_DIR / "cross_train_logs" / f"{experiment_name}_eval.log"

    cmd = [
        PYTHON_EXEC, "VP_code/restore.py",
        "--name", experiment_name,
        "--model_name", arch["model_name"],
        "--model_path_first", str(checkpoint_path),
        "--model_path_second", str(checkpoint_path),
        "--input_video_url", str(BENCHMARK_INPUT),
        "--temporal_length", "15",
        "--temporal_stride", "3",
        "--max_recursion", "1",
        "--recursion_threshold", "43",
        "--save_place", str(repo / "OUTPUT"),
    ]
    with open(log_path, "a") as lf:
        ret = subprocess.run(cmd, cwd=str(repo), stdout=lf, stderr=subprocess.STDOUT)

    if ret.returncode != 0:
        print(f"[eval:rrtn] restore.py failed (rc={ret.returncode})")
        return None

    # restore.py creates test_results_15_rec1 under experiment_name in OUTPUT
    result_root = repo / "OUTPUT" / experiment_name
    dirs = sorted(result_root.glob("test_results_*"))
    return dirs[-1] if dirs else None


def run_inference_rtn_mamba(
    arch_name: str,
    experiment_name: str,
    checkpoint_path: Path,
) -> Optional[Path]:
    """Run test.py for RTN or MambaOFR.
    Returns the results directory, or None on failure."""
    arch = ARCH_CONFIGS[arch_name]
    repo = arch["repo"]
    iter_num = checkpoint_path.stem.split("_")[-1]

    _build_eval_config_rtn_mamba(arch_name, experiment_name)
    log_path = METRICS_DIR / "cross_train_logs" / f"{experiment_name}_eval.log"

    save_place = str(repo / "OUTPUT")
    cmd = [
        PYTHON_EXEC, "VP_code/test.py",
        "--name", experiment_name,
        "--model_name", arch["model_name"],
        "--which_iter", iter_num,
        "--input_video_url", str(BENCHMARK_INPUT),
        "--gt_video_url", str(BENCHMARK_GT),
        "--temporal_length", "15",
        "--temporal_stride", "3",
        "--save_place", save_place,
    ]
    with open(log_path, "a") as lf:
        ret = subprocess.run(cmd, cwd=str(repo), stdout=lf, stderr=subprocess.STDOUT)

    if ret.returncode != 0:
        print(f"[eval:{arch_name}] test.py failed (rc={ret.returncode})")
        return None

    result_root = repo / "OUTPUT" / experiment_name
    dirs = sorted(result_root.glob("test_results_*"))
    return dirs[-1] if dirs else None


def evaluate_results_dir(results_dir: Path, arch_name: str) -> Dict:
    """Call metrics_engine.evaluate_results() on the results directory."""
    try:
        from metrics_engine import evaluate_results
        from common import load_yaml

        config = load_yaml(HERRAMIENTAS_DIR / "autosearch.yaml")
        per_model_dir = _ensure(METRICS_DIR / "per_model_arch" / arch_name)
        metrics = evaluate_results(
            config=config,
            results_root=results_dir,
            output_dir=per_model_dir,
            grayscale_gt=(arch_name == "rrtn"),
            gt_name_map={"000_RRTN": "000_original", "000_mio": "000_original"},
        )
        return metrics or {}
    except Exception as e:
        print(f"[eval:{arch_name}] evaluate_results failed: {e}")
        return {}


def evaluate_architecture(
    arch_name: str,
    experiment_name: str,
    checkpoint_path: Path,
) -> Dict:
    """Run inference + metrics for one architecture."""
    print(f"\n[eval:{arch_name}] Evaluando {checkpoint_path.name}...")

    if arch_name == "rrtn":
        results_dir = run_inference_rrtn(experiment_name, checkpoint_path)
    else:
        results_dir = run_inference_rtn_mamba(arch_name, experiment_name, checkpoint_path)

    if not results_dir or not results_dir.exists():
        print(f"[eval:{arch_name}] Could not get a results directory.")
        return {}

    metrics = evaluate_results_dir(results_dir, arch_name)
    print(f"[eval:{arch_name}] PSNR={metrics.get('PSNR','N/A')}  SSIM={metrics.get('SSIM','N/A')}  "
          f"LPIPS={metrics.get('LPIPS','N/A')}")
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Composite score y CSV
# ─────────────────────────────────────────────────────────────────────────────

def _composite_score(metrics_list: List[Dict]) -> List[float]:
    """Compute the normalised composite_score for a list of results.

    Min-max per metric. HIB metrics → higher normalised = better.
    LIB metrics → lower normalised = better (inverted).
    Returns a list of scores in [0,1], in the same order.
    """
    scores = [0.0] * len(metrics_list)
    for metric, weight in COMPOSITE_WEIGHTS.items():
        vals = []
        for m in metrics_list:
            v = m.get(metric)
            vals.append(float(v) if v not in (None, "") else float("nan"))

        valid_vals = [v for v in vals if not np.isnan(v)]
        if not valid_vals:
            continue
        vmin, vmax = min(valid_vals), max(valid_vals)
        rng = vmax - vmin if vmax != vmin else 1.0

        for i, v in enumerate(vals):
            if np.isnan(v):
                continue
            normalized = (v - vmin) / rng
            if metric not in HIGHER_IS_BETTER:
                normalized = 1.0 - normalized
            scores[i] += weight * normalized

    return scores


def write_results_csv(results: List[Dict], output_path: Path) -> None:
    """Save the results sorted by descending composite_score."""
    if not results:
        print("[csv] No results to save.")
        return

    metrics_list = [r.get("metrics", {}) for r in results]
    scores = _composite_score(metrics_list)

    rows = []
    for i, (r, score) in enumerate(zip(results, scores)):
        m = r.get("metrics", {})
        src = r.get("data_sources", "")
        dataset_label = src.split("_")[0].upper() if src else ""
        row = {
            "rank": i + 1,
            "arch": r.get("arch", ""),
            "dataset": dataset_label,
            "experiment_name": r.get("experiment_name", ""),
            "checkpoint_path": str(r.get("checkpoint_path", "")),
            "data_sources": src,
            "training_iters": r.get("training_iters", ""),
            "composite_score": f"{score:.6f}",
        }
        for mn in METRIC_NAMES:
            row[mn] = m.get(mn, "")
        row["_sort_score"] = score
        rows.append(row)

    rows.sort(key=lambda x: x.pop("_sort_score"), reverse=True)
    for i, row in enumerate(rows, 1):
        row["rank"] = i

    # Merge with the existing CSV, if any
    existing_rows: Dict[str, Dict] = {}
    if output_path.exists():
        with open(output_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                existing_rows[row.get("experiment_name", "")] = row

    for row in rows:
        existing_rows[row["experiment_name"]] = row

    all_rows = sorted(existing_rows.values(),
                      key=lambda x: float(x.get("composite_score", 0) or 0),
                      reverse=True)
    for i, row in enumerate(all_rows, 1):
        row["rank"] = i

    _ensure(output_path.parent)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\n[csv] Results saved to {output_path} ({len(all_rows)} rows)")


# ─────────────────────────────────────────────────────────────────────────────
# Orquestador paralelo
# ─────────────────────────────────────────────────────────────────────────────

def _run_parallel(
    archs: List[str],
    cross_dir: Path,
    time_limit_hours: float,
    max_scenes_per_arch: Optional[int],
    only_datasets: Optional[List[str]] = None,
    max_iters_override: Optional[int] = None,
) -> None:
    """Start one subprocess per arch, each training its 3 variants, in parallel."""
    script = Path(__file__).resolve()
    log_dir = HERRAMIENTAS_DIR / "parallel_logs"
    log_dir.mkdir(exist_ok=True)

    STAGGER_SECS = 180  # 3 min between starts: avoids OOM from simultaneous VRAM init peaks

    procs = []
    env = {**os.environ, "MKL_THREADING_LAYER": "GNU", "CUDA_VISIBLE_DEVICES": "0"}
    for i, arch in enumerate(archs):
        if i > 0:
            print(f"[parallel] Waiting {STAGGER_SECS}s before starting {arch.upper()} "
                  f"(avoids OOM from simultaneous VRAM init)...")
            time.sleep(STAGGER_SECS)
        cmd = [
            PYTHON_EXEC, str(script),
            "--time-limit", str(time_limit_hours),
            "--only-archs", arch,
            "--data-dir", str(cross_dir),
        ]
        if max_scenes_per_arch:
            cmd += ["--max-scenes", str(max_scenes_per_arch)]
        if only_datasets:
            cmd += ["--only-datasets"] + only_datasets
        if max_iters_override is not None:
            cmd += ["--max-iters", str(max_iters_override)]
        log_path = log_dir / f"{arch}.log"
        lf = open(log_path, "w", buffering=1)
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        procs.append((arch, proc, lf, log_path))
        print(f"[parallel] Lanzado {arch.upper()} — PID={proc.pid}  log={log_path}")

    print(f"\n[parallel] The 3 trainings run at once. Waiting {time_limit_hours}h...\n")

    try:
        while procs:
            for arch, proc, lf, log_path in list(procs):
                rc = proc.poll()
                if rc is not None:
                    lf.close()
                    procs.remove((arch, proc, lf, log_path))
                    print(f"[parallel] {arch.upper()} ended (rc={rc})")
            if procs:
                time.sleep(30)
    except KeyboardInterrupt:
        print("\n[parallel] Interrupted — stopping subprocesses...")
        for arch, proc, lf, _ in procs:
            proc.terminate()
        for arch, proc, lf, _ in procs:
            proc.wait()
            lf.close()

    print(f"\n[parallel] All trainings have finished.")
    print(f"  Logs in: {log_dir}")


def _run_sequential(
    archs: List[str],
    cross_dir: Path,
    time_limit_hours: float,
    max_scenes_per_arch: Optional[int],
    only_datasets: Optional[List[str]] = None,
    max_iters_override: Optional[int] = None,
) -> None:
    """Start one subprocess per arch ONE AT A TIME: waits for it to end before the next."""
    script = Path(__file__).resolve()
    log_dir = HERRAMIENTAS_DIR / "parallel_logs"
    log_dir.mkdir(exist_ok=True)

    env = {**os.environ, "MKL_THREADING_LAYER": "GNU", "CUDA_VISIBLE_DEVICES": "0"}
    for arch in archs:
        cmd = [
            PYTHON_EXEC, str(script),
            "--time-limit", str(time_limit_hours),
            "--only-archs", arch,
            "--data-dir", str(cross_dir),
        ]
        if max_scenes_per_arch:
            cmd += ["--max-scenes", str(max_scenes_per_arch)]
        if only_datasets:
            cmd += ["--only-datasets"] + only_datasets
        if max_iters_override is not None:
            cmd += ["--max-iters", str(max_iters_override)]
        log_path = log_dir / f"{arch}.log"
        print(f"\n[sequential] Lanzando {arch.upper()} — log={log_path}")
        with open(log_path, "w", buffering=1) as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
            try:
                proc.wait()
            except KeyboardInterrupt:
                print(f"\n[sequential] Interrupted — stopping {arch.upper()}...")
                proc.terminate()
                proc.wait()
                return
        print(f"[sequential] {arch.upper()} ended (rc={proc.returncode})")

    print(f"\n[sequential] All trainings have finished.")
    print(f"  Logs in: {log_dir}")


# ─────────────────────────────────────────────────────────────────────────────
# Orquestador principal
# ─────────────────────────────────────────────────────────────────────────────

def run_cross_training(
    time_limit_hours: float = 6.0,
    only_archs: Optional[List[str]] = None,
    only_datasets: Optional[List[str]] = None,
    max_scenes_per_arch: Optional[int] = None,
    skip_datagen: bool = False,
    data_dir: Optional[str] = None,
    datagen_only: bool = False,
    datagen_val: bool = False,
    parallel: bool = False,
    sequential: bool = False,
    max_iters_override: Optional[int] = None,
) -> None:
    """Orchestrate the N×N matrix of trainings.

    For each pair (arch_train, arch_data):
      - arch_train == arch_data → ONLINE: GT=REDS, the arch generates its own LQ
                                   (texture_template=noise_data, use_precomputed=False)
      - arch_train != arch_data → OFFLINE: LQ precomputed from arch_data
                                   (texture_template=., use_precomputed=True)

    Total: 9 models for 3 architectures (N² for any N).
    """
    t_total_start = time.time()
    all_archs = list(ARCH_CONFIGS.keys())            # always the 3 archs (data sources)
    archs_to_train = only_archs or all_archs          # which to train (may be a subset)
    n_total = len(archs_to_train) * len(all_archs)    # each arch_train is trained × every dataset
    scenes_desc = f"{max_scenes_per_arch} scenes" if max_scenes_per_arch else "all (240 REDS)"

    print(f"\n{'='*60}")
    print(f"CROSS-TRAINING — MATRIX {len(archs_to_train)}×{len(all_archs)} = {n_total} trainings")
    print(f"  Archs to train: {archs_to_train}")
    print(f"  Datasets (sources): {all_archs}")
    print(f"  Per arch: 1 online (own data) + {len(all_archs)-1} offline (other archs' data)")
    print(f"  Time limit: {time_limit_hours}h per model")
    print(f"  GT scenes: {scenes_desc}")
    print(f"{'='*60}\n")

    # Step 0: check the flow models (does not modify the repos)
    flow_ok = prepare_flow_models()
    archs_to_train = [a for a in archs_to_train if flow_ok.get(a, False)]
    if not archs_to_train:
        print("[orchestrator] ERROR: no architecture has its flow model available.")
        print("  Ejecuta manualmente:\n"
              f"    mkdir -p {RTN_REPO}/pretrained_models\n"
              f"    ln -s {RRTN_REPO}/pretrained_models/raft-sintel.pth "
              f"{RTN_REPO}/pretrained_models/raft-sintel.pth\n"
              f"    ln -s {RRTN_REPO}/pretrained_models/raft-sintel.pth "
              f"{MAMBA_REPO}/pretrained_models/raft-sintel.pth")
        return

    # Step 1: generate one precomputed dataset per architecture (for the offline trainings)
    # Data of all 3 archs are always generated/used, even if only a subset is trained.
    ts = _ts()
    if data_dir:
        cross_dir = Path(data_dir)
        splits = ["train", "val"] if datagen_val else ["train"]
        archs_to_generate = only_archs if only_archs else all_archs
        arch_datasets = generate_per_arch_datasets(cross_dir, archs_to_generate, max_scenes_per_arch, splits=splits)
        # Fill in archs that were not generated (only point at their paths)
        for arch in all_archs:
            if arch not in arch_datasets:
                arch_datasets[arch] = (cross_dir / arch / "GT" / "train", cross_dir / arch / "LQ" / "train")
        elapsed_datagen = time.time() - t_total_start
        print(f"[datagen] Data ready in: {cross_dir}")
    elif skip_datagen:
        cross_dirs = sorted(PROJECT_ROOT.glob("cross_train_data_*"))
        if not cross_dirs:
            raise FileNotFoundError(
                "No cross_train_data_* found. Run without --skip-datagen."
            )
        cross_dir = cross_dirs[-1]
        arch_datasets = {
            arch: (cross_dir / arch / "GT" / "train", cross_dir / arch / "LQ" / "train")
            for arch in all_archs
        }
        elapsed_datagen = 0.0
        print(f"[datagen] Reusing data: {cross_dir}")
    else:
        cross_dir = PROJECT_ROOT / f"cross_train_data_{ts}"
        print(f"[datagen] Generating 1 dataset per architecture in {cross_dir} ...")
        archs_to_generate = only_archs if only_archs else all_archs
        splits = ["train", "val"] if datagen_val else ["train"]
        arch_datasets = generate_per_arch_datasets(cross_dir, archs_to_generate, max_scenes_per_arch, splits=splits)
        elapsed_datagen = time.time() - t_total_start

    print(f"\n[datagen] Datasets ready ({elapsed_datagen/60:.1f}min)")
    print(f"[datagen] DATA_DIR={cross_dir}")

    if datagen_only:
        print("\n[datagen] --datagen-only set, exiting without training.")
        return

    if parallel:
        _run_parallel(archs_to_train, cross_dir, time_limit_hours, max_scenes_per_arch, only_datasets, max_iters_override)
        return

    if sequential:
        _run_sequential(archs_to_train, cross_dir, time_limit_hours, max_scenes_per_arch, only_datasets, max_iters_override)
        return

    # Step 2: budget per model
    # --time-limit = hours PER MODEL (not in total)
    n_models = len(archs_to_train) * len(all_archs)
    eval_budget_per_model = 600  # ~10 min per model
    if max_iters_override is not None:
        # With --max-iters, training stops at an iteration, not at a time.
        # A huge budget is set so that run_timed_training never kills the process.
        train_budget_per_model = 200 * 3600  # 200h → practically unlimited
    else:
        train_budget_per_model = time_limit_hours * 3600  # each model has its own full time
    total_budget = n_models * train_budget_per_model  # bug fix: total = n_models × 6h, not 1 × 6h

    iter_estimates = {"rrtn": 2.0, "rtn": 3.5, "mamba": 3.0}

    print(f"\n[plan] {n_models} trainings — {time_limit_hours}h per model "
          f"(estimated total: {n_models * (time_limit_hours + eval_budget_per_model/3600):.1f}h sequential)")

    # Step 3: train the arch_train × arch_data matrix
    run_id = ts
    trained_models: List[Dict] = []

    datasets_to_use = only_datasets if only_datasets else all_archs

    for arch_train in archs_to_train:
        for arch_data in sorted(datasets_to_use, key=lambda a: a == arch_train):  # own data last
            is_own = (arch_train == arch_data)

            if is_own:
                # Online: the arch generates its own LQ in the dataloader
                gt_train_root: Path = REDS_TRAIN
                lq_train_root: Path = REDS_TRAIN
                gt_val_root:   Path = REDS_VAL
                lq_val_root:   Path = REDS_VAL
                online_degradation = True
                data_src_str = f"{arch_data}_native"
                mode_tag = "online"
            else:
                # Offline: use the LQ precomputed by arch_data's pipeline
                gt_train_root, lq_train_root = arch_datasets[arch_data]
                gt_val_root = cross_dir / arch_data / "GT" / "val"
                lq_val_root = cross_dir / arch_data / "LQ" / "val"
                online_degradation = False
                data_src_str = f"{arch_data}_precomputed"
                mode_tag = "offline"

            iter_time = iter_estimates.get(arch_train, 3.0)
            if max_iters_override is not None:
                max_iters = max_iters_override
            else:
                max_iters = int(train_budget_per_model / iter_time)
            save_freq = max(1000, min(5000, max_iters // 4))
            max_iters = max(save_freq, max_iters)

            experiment_name = f"ct_{arch_train}_data_{arch_data}_{run_id}"

            print(f"\n{'─'*50}")
            print(f"[{mode_tag.upper()}] arch={arch_train.upper()}  data={arch_data.upper()}")
            print(f"  experiment: {experiment_name}")
            print(f"  max_iters≈{max_iters}  save_freq={save_freq}")
            if is_own:
                print(f"  train GT+LQ: {REDS_TRAIN}  (online noise_data)")
                print(f"  val   GT+LQ: {REDS_VAL}")
            else:
                print(f"  train GT: {gt_train_root}")
                print(f"  train LQ: {lq_train_root}")
                print(f"  val   GT: {gt_val_root}  {'✓' if gt_val_root.exists() else '✗ (fallback REDS_VAL)'}")
                print(f"  val   LQ: {lq_val_root}  {'✓' if lq_val_root.exists() else '✗ (fallback REDS_VAL)'}")

            build_training_config(
                arch_name=arch_train,
                experiment_name=experiment_name,
                gt_train_root=gt_train_root,
                lq_train_root=lq_train_root,
                max_iters=max_iters,
                save_freq=save_freq,
                online_degradation=online_degradation,
                gt_val_root=gt_val_root,
                lq_val_root=lq_val_root,
            )

            elapsed_now = time.time() - t_total_start
            models_remaining = n_models - len(trained_models)
            eval_reserve = eval_budget_per_model * models_remaining
            actual_budget = min(train_budget_per_model, total_budget - elapsed_now - eval_reserve)
            actual_budget = max(120, actual_budget)

            checkpoint = run_timed_training(
                arch_name=arch_train,
                experiment_name=experiment_name,
                time_budget_secs=actual_budget,
            )

            trained_models.append({
                "arch": arch_train,
                "experiment_name": experiment_name,
                "checkpoint": checkpoint,
                "data_sources": data_src_str,
                "training_type": mode_tag,
            })
        else:
            continue
        break  # leave the outer loop if the inner one was interrupted

    # Step 4: evaluate every trained model
    print(f"\n{'='*60}")
    print(f"FINAL EVALUATION ({len(trained_models)} models)")
    print(f"{'='*60}")

    final_results: List[Dict] = []
    for model_info in trained_models:
        arch_name = model_info["arch"]
        checkpoint = model_info["checkpoint"]

        if checkpoint is None:
            print(f"[eval:{arch_name}] No checkpoint, skipping.")
            continue

        ckpt_stem = checkpoint.stem
        training_iters = ckpt_stem.split("_")[-1].lstrip("0") or "0"

        metrics = evaluate_architecture(
            arch_name=arch_name,
            experiment_name=model_info["experiment_name"],
            checkpoint_path=checkpoint,
        )

        final_results.append({
            "arch": arch_name,
            "experiment_name": model_info["experiment_name"],
            "checkpoint_path": checkpoint,
            "data_sources": model_info["data_sources"],
            "training_iters": training_iters,
            "metrics": metrics,
        })

    # Paso 5: Guardar CSV
    write_results_csv(final_results, OUTPUT_CSV)

    elapsed_total = time.time() - t_total_start
    print(f"\n{'='*60}")
    print(f"FINISHED in {elapsed_total/3600:.2f}h  |  {len(final_results)} models evaluated")
    print(f"Results: {OUTPUT_CSV}")
    print(f"{'='*60}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "N×N cross-training matrix: each architecture trains on its own dataset "
            "(online, LQ generated in the dataloader) and on the precomputed dataset of each "
            "other architecture (offline, LQ already generated). 9 models for 3 architectures."
        )
    )
    parser.add_argument(
        "--time-limit", type=float, default=6.0,
        help="Time limit in hours (default: 6)"
    )
    parser.add_argument(
        "--only-archs", nargs="+", choices=list(ARCH_CONFIGS.keys()),
        help="Train only these architectures (default: all)"
    )
    parser.add_argument(
        "--only-datasets", nargs="+", choices=list(ARCH_CONFIGS.keys()),
        help="Use only these source datasets (default: all). E.g. --only-datasets rtn mamba"
    )
    parser.add_argument(
        "--max-scenes", type=int, default=None,
        help="Limit the scenes per architecture when generating datasets (default: all, 240 REDS)"
    )
    parser.add_argument(
        "--skip-datagen", action="store_true",
        help="Do not regenerate datasets; reuse the most recent cross_train_data_*"
    )
    parser.add_argument(
        "--data-dir", type=str, default=None,
        help="Path to an existing cross_train_data ({arch}/GT/train and {arch}/LQ/train)"
    )
    parser.add_argument(
        "--datagen-only", action="store_true",
        help="Only generate the datasets (no training); prints the DATA_DIR to use with --data-dir"
    )
    parser.add_argument(
        "--datagen-val", action="store_true",
        help="Also generate a val split besides train (or only val when combined with --datagen-only)"
    )
    parser.add_argument(
        "--parallel", action="store_true",
        help="Train the 3 architectures at once (needs enough VRAM for all 3)"
    )
    parser.add_argument(
        "--sequential", action="store_true",
        help="Train the 3 architectures one after another (recommended with a limited GPU)"
    )
    parser.add_argument(
        "--max-iters", type=int, default=None,
        help="Stop each training at this exact iteration (overrides the per-model time limit)"
    )
    args = parser.parse_args()

    run_cross_training(
        time_limit_hours=args.time_limit,
        only_archs=args.only_archs,
        only_datasets=args.only_datasets,
        max_scenes_per_arch=args.max_scenes,
        skip_datagen=args.skip_datagen,
        data_dir=args.data_dir,
        datagen_only=args.datagen_only,
        datagen_val=args.datagen_val,
        parallel=args.parallel,
        sequential=args.sequential,
        max_iters_override=args.max_iters,
    )


if __name__ == "__main__":
    main()
