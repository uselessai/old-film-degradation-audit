from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import lpips
import numpy as np
import piq
import pyiqa
import torch
import torchvision.transforms as T
from PIL import Image
from scipy.spatial.distance import jensenshannon
from scipy.special import rel_entr
from skimage.measure import shannon_entropy
from skimage.metrics import structural_similarity

from common import dump_json, ensure_dir
from csv_logger import METRIC_NAMES


def _mean(values: List[float]) -> Optional[float]:
    values = [value for value in values if value is not None and np.isfinite(value)]
    if not values:
        return None
    return float(np.mean(values))


def _load_bgr(path: Path):
    return cv2.imread(str(path), cv2.IMREAD_COLOR)


def _load_gray(path: Path):
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


def _compute_psnr(img: np.ndarray, ref: np.ndarray) -> float:
    mse = np.mean((img.astype(np.float32) - ref.astype(np.float32)) ** 2)
    if mse == 0:
        return float("inf")
    return float(20 * math.log10(255.0 / math.sqrt(mse)))


def _lpips_pair(a_bgr: np.ndarray, b_bgr: np.ndarray, model, device) -> float:
    a_rgb = cv2.cvtColor(a_bgr, cv2.COLOR_BGR2RGB)
    b_rgb = cv2.cvtColor(b_bgr, cv2.COLOR_BGR2RGB)
    t1 = torch.tensor(a_rgb).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
    t2 = torch.tensor(b_rgb).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
    with torch.no_grad():
        return float(model(t1, t2).item())


def _niqe_score(img_uint8_hwc: np.ndarray, metric, device) -> float:
    img = img_uint8_hwc
    if img.ndim == 2:
        img = np.expand_dims(img, axis=2)
    if img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    if img.shape[2] == 4:
        img = img[:, :, :3]
    rgb = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2RGB)
    tensor = torch.tensor(rgb).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
    with torch.no_grad():
        return float(metric(tensor).item())


def _brisque_score(img: np.ndarray, to_tensor) -> float:
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb.astype(np.uint8), mode="RGB")
    return float(piq.brisque(to_tensor(pil).unsqueeze(0), data_range=1.0).item())


def _pyiqa_noref_score(img_bgr: np.ndarray, metric, device) -> float:
    """No-reference IQA via pyiqa (MUSIQ, CLIPIQA). Espera BGR uint8 HxWx3."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.tensor(rgb).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
    with torch.no_grad():
        return float(metric(tensor).item())


def _dists_pair(out_bgr: np.ndarray, gt_bgr: np.ndarray, metric, device) -> float:
    """DISTS full-reference (output vs GT) via pyiqa. Menor = mejor."""
    out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
    gt_rgb = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)
    t_out = torch.tensor(out_rgb).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
    t_gt = torch.tensor(gt_rgb).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
    with torch.no_grad():
        return float(metric(t_out, t_gt).item())


def _gray_hist(img_gray: np.ndarray, bins: int = 64) -> np.ndarray:
    hist = cv2.calcHist([img_gray], [0], None, [bins], [0, 256]).flatten()
    hist = hist.astype(np.float64) + 1e-8
    return hist / hist.sum()


def _flicker(gray_seq: List[np.ndarray]) -> Optional[float]:
    if len(gray_seq) < 2:
        return None
    means = [float(np.mean(frame)) for frame in gray_seq]
    return float(np.std(np.abs(np.diff(means))) / (np.mean(means) + 1e-8))


def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64) + 1e-8
    q = np.asarray(q, dtype=np.float64) + 1e-8
    p /= p.sum()
    q /= q.sum()
    return float(jensenshannon(p, q, base=2.0) ** 2)


def _cdc(gray_seq: List[np.ndarray], bins: int = 64) -> Optional[float]:
    if len(gray_seq) < 5:
        return None
    histograms = [_gray_hist(frame, bins=bins) for frame in gray_seq]
    values = []
    for offset in [1, 2, 4]:
        if len(histograms) <= offset:
            continue
        js_values = [_js_divergence(histograms[idx], histograms[idx + offset]) for idx in range(len(histograms) - offset)]
        if js_values:
            values.append(float(np.mean(js_values)))
    return float(np.mean(values)) if values else None


def _scene_dirs(root: Path, allowed_exts: set[str]) -> List[Path]:
    scene_dirs = []
    for current_root, _, files in os.walk(root):
        if any(Path(name).suffix.lower() in allowed_exts for name in files):
            scene_dirs.append(Path(current_root))
    return sorted(scene_dirs)


def _scene_images(scene_dir: Path, allowed_exts: set[str]) -> List[Path]:
    return sorted([path for path in scene_dir.iterdir() if path.is_file() and path.suffix.lower() in allowed_exts])


def _reference_histogram(reference_root: Path, allowed_exts: set[str]) -> Optional[np.ndarray]:
    if not reference_root.exists():
        return None
    histograms = []
    for scene_dir in _scene_dirs(reference_root, allowed_exts):
        for frame_path in _scene_images(scene_dir, allowed_exts):
            gray = _load_gray(frame_path)
            if gray is not None:
                histograms.append(_gray_hist(gray))
    if not histograms:
        return None
    ref = np.mean(np.stack(histograms), axis=0)
    ref = ref + 1e-8
    return ref / ref.sum()


def evaluate_results(
    config: Dict,
    results_root: Path,
    output_dir: Path,
    grayscale_gt: bool = False,
    gt_name_map: Optional[Dict[str, str]] = None,
) -> Dict:
    for _required in ("paths", "evaluation", "metrics"):
        if _required not in config:
            raise KeyError(f"evaluate_results: config missing required key '{_required}' — pass the full config dict, not a partial one")
    evaluation_cfg = config["evaluation"]
    metrics_cfg = config["metrics"]
    gt_root = Path(config["paths"]["benchmark_gt"])
    style_root = Path(config["paths"]["real_style_reference"])
    allowed_exts = set(ext.lower() for ext in evaluation_cfg["image_extensions"])
    gt_whitelist = set(evaluation_cfg.get("gt_scene_whitelist") or [])
    no_ref_whitelist = set(evaluation_cfg.get("no_ref_scene_whitelist") or [])
    _gt_name_map: Dict[str, str] = gt_name_map or {}

    ensure_dir(output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_model = lpips.LPIPS(net="alex").to(device)
    niqe_metric = pyiqa.create_metric("niqe", device=str(device))
    musiq_metric = pyiqa.create_metric("musiq", device=str(device))
    clipiqa_metric = pyiqa.create_metric("clipiqa", device=str(device))
    dists_metric = pyiqa.create_metric("dists", device=str(device))
    to_tensor = T.ToTensor()
    ref_hist = _reference_histogram(style_root, allowed_exts)

    per_scene_rows: List[Dict] = []
    for scene_dir in _scene_dirs(results_root, allowed_exts):
        scene_name = scene_dir.name
        if no_ref_whitelist and scene_name not in no_ref_whitelist and scene_name not in gt_whitelist:
            continue

        frame_paths = _scene_images(scene_dir, allowed_exts)
        rgb_seq = []
        gray_seq = []
        niqe_vals = []
        brisque_vals = []
        musiq_vals = []
        clipiqa_vals = []
        entropy_vals = []
        lpips_temp_vals = []
        histograms = []

        prev_frame = None
        for frame_path in frame_paths:
            current = _load_bgr(frame_path)
            if current is None:
                continue
            rgb_seq.append(current)
            gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
            gray_seq.append(gray)
            histograms.append(_gray_hist(gray))
            niqe_vals.append(_niqe_score(current, niqe_metric, device))
            brisque_vals.append(_brisque_score(current, to_tensor))
            musiq_vals.append(_pyiqa_noref_score(current, musiq_metric, device))
            clipiqa_vals.append(_pyiqa_noref_score(current, clipiqa_metric, device))
            entropy_vals.append(float(shannon_entropy(gray)))
            if prev_frame is not None:
                lpips_temp_vals.append(_lpips_pair(prev_frame, current, lpips_model, device))
            prev_frame = current

        row = {
            "scene": scene_name,
            "frames": len(gray_seq),
            "LPIPS_temp": _mean(lpips_temp_vals),
            "BRISQUE": _mean(brisque_vals),
            "NIQE": _mean(niqe_vals),
            "MUSIQ": _mean(musiq_vals),
            "CLIPIQA": _mean(clipiqa_vals),
            "entropy_mean": _mean(entropy_vals),
            "flicker_index": _flicker(gray_seq),
            "cdc_index": _cdc(gray_seq),
            "niqe_std": float(np.std(niqe_vals)) if niqe_vals else None,
            "PSNR": None,
            "SSIM": None,
            "LPIPS": None,
            "DISTS": None,
            "js_vs_real_histogram": None,
            "kl_to_real_histogram": None,
        }

        if histograms and ref_hist is not None:
            mean_hist = np.mean(np.stack(histograms), axis=0)
            mean_hist = mean_hist + 1e-8
            mean_hist = mean_hist / mean_hist.sum()
            row["js_vs_real_histogram"] = float(jensenshannon(mean_hist, ref_hist, base=2.0) ** 2)
            row["kl_to_real_histogram"] = float(np.sum(rel_entr(mean_hist, ref_hist)))

        gt_dir_name = _gt_name_map.get(scene_name, scene_name)
        if scene_name in gt_whitelist and (gt_root / gt_dir_name).exists():
            gt_scene_dir = gt_root / gt_dir_name
            gt_map = {path.name: path for path in _scene_images(gt_scene_dir, allowed_exts)}
            paired = []
            for frame_path in frame_paths:
                gt_path = gt_map.get(frame_path.name)
                if gt_path:
                    paired.append((frame_path, gt_path))

            psnr_vals = []
            ssim_vals = []
            lpips_vals = []
            dists_vals = []
            for output_path, gt_path in paired:
                output_img = _load_bgr(output_path)
                gt_img = _load_bgr(gt_path)
                if output_img is None or gt_img is None:
                    continue
                if output_img.shape != gt_img.shape:
                    gt_img = cv2.resize(gt_img, (output_img.shape[1], output_img.shape[0]), interpolation=cv2.INTER_AREA)
                if grayscale_gt:
                    gt_gray_ch = cv2.cvtColor(gt_img, cv2.COLOR_BGR2GRAY)
                    gt_img = cv2.cvtColor(gt_gray_ch, cv2.COLOR_GRAY2BGR)
                psnr_vals.append(_compute_psnr(output_img, gt_img))
                output_gray = cv2.cvtColor(output_img, cv2.COLOR_BGR2GRAY)
                gt_gray = cv2.cvtColor(gt_img, cv2.COLOR_BGR2GRAY)
                ssim_vals.append(float(structural_similarity(output_gray, gt_gray, data_range=255)))
                lpips_vals.append(_lpips_pair(output_img, gt_img, lpips_model, device))
                dists_vals.append(_dists_pair(output_img, gt_img, dists_metric, device))

            row["PSNR"] = _mean(psnr_vals)
            row["SSIM"] = _mean(ssim_vals)
            row["LPIPS"] = _mean(lpips_vals)
            row["DISTS"] = _mean(dists_vals)

        per_scene_rows.append(row)

    summary = {metric: _mean([row.get(metric) for row in per_scene_rows]) for metric in METRIC_NAMES}
    summary["scene_count"] = len(per_scene_rows)
    summary["results_root"] = str(results_root)

    summary_path = output_dir / "metrics_summary.json"
    per_scene_path = output_dir / "metrics_per_scene.json"
    dump_json(summary_path, summary)
    dump_json(per_scene_path, per_scene_rows)

    csv_path = output_dir / "metrics_per_scene.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["scene", "frames"] + METRIC_NAMES
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in per_scene_rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})

    return summary


def compare_with_baseline(candidate: Dict, baseline: Dict, config: Dict) -> Dict:
    higher_is_better = set(config["metrics"]["higher_is_better"])
    promotion_weights = config["metrics"]["promotion_weights"]
    analysis_weights = config["metrics"]["analysis_weights"]

    comparison = {}
    promotion_score = 0.0
    analysis_score = 0.0

    for metric in METRIC_NAMES:
        baseline_value = baseline.get(metric)
        candidate_value = candidate.get(metric)
        comparison[f"baseline_{metric}"] = baseline_value
        comparison[f"delta_{metric}"] = None
        if baseline_value is None or candidate_value is None:
            continue
        delta = float(candidate_value) - float(baseline_value)
        comparison[f"delta_{metric}"] = delta
        denom = abs(float(baseline_value)) if float(baseline_value) not in {0.0, -0.0} else 1.0
        normalized = delta / denom
        if metric not in higher_is_better:
            normalized *= -1.0
        if metric in promotion_weights:
            promotion_score += float(promotion_weights[metric]) * normalized
        if metric in analysis_weights:
            analysis_score += float(analysis_weights[metric]) * normalized

    psnr_improved = (
        candidate.get("PSNR") is not None
        and baseline.get("PSNR") is not None
        and float(candidate["PSNR"]) > float(baseline["PSNR"])
    )
    ssim_improved = (
        candidate.get("SSIM") is not None
        and baseline.get("SSIM") is not None
        and float(candidate["SSIM"]) > float(baseline["SSIM"])
    )
    comparison["gate1_psnr_or_ssim"] = bool(psnr_improved or ssim_improved)
    comparison["gate2_positive_promotion"] = bool(promotion_score > 0.0)
    comparison["promotion_score"] = promotion_score
    comparison["analysis_score"] = analysis_score
    return comparison


def row_to_metric_dict(row: Dict[str, str]) -> Dict[str, Optional[float]]:
    metrics = {}
    for metric in METRIC_NAMES:
        raw = row.get(metric, "")
        if raw in {"", None}:
            metrics[metric] = None
            continue
        try:
            metrics[metric] = float(raw)
        except ValueError:
            metrics[metric] = None
    return metrics
