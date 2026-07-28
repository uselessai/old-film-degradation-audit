#!/usr/bin/env python
"""
Evaluación comparativa JUSTA sobre el set Fix B (full-reference).

Ver documentacion/13-diagnostico-y-fixes-comparacion-justa.md

Infiere con cada checkpoint sobre dataset/fair_testset/LQ (degradación neutral,
no vista por ningún modelo) y mide contra dataset/fair_testset/GT:
    PSNR, SSIM, LPIPS, DISTS
Produce una tabla comparativa (baseline vs fine-tune vs from-scratch) lista
para el artículo, con deltas respecto al baseline.

Uso:
    # autodetecta baseline + finetune_fair_rrtn + scratch_fair_rrtn
    python eval_fair_testset.py

    # o explícito:
    python eval_fair_testset.py --models baseline=/ruta/net_G_20000.pth finetune=/ruta/net_G_4000.pth

La inferencia reutiliza VP_code/restore.py (mismo camino que el pipeline real).
"""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

HERRAMIENTAS = Path(__file__).resolve().parent
AUTOSEARCH_YAML = HERRAMIENTAS / "autosearch.yaml"
STRICT_METRICS = ("PSNR", "SSIM", "LPIPS", "DISTS")


class StrictFullRefError(RuntimeError):
    """The frozen full-reference benchmark contract was violated."""


def load_yaml(p):
    with open(p) as fh:
        return yaml.safe_load(fh)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def strict_tree_digest(root: Path):
    """Hash sorted ``relative path || file hash`` records, with no separators."""
    digest = hashlib.sha256()
    files = sorted(path for path in root.rglob("*") if path.is_file())
    for path in files:
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(sha256_file(path).encode("ascii"))
    return digest.hexdigest()


def load_strict_fair_manifest(path: Path):
    try:
        value = json.loads(path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise StrictFullRefError(f"invalid strict fair manifest {path}: {exc}") from exc
    if not isinstance(value, dict) or value.get("schema") != "fair-testset-v1":
        raise StrictFullRefError(f"unsupported strict fair manifest: {path}")
    return value


def _strict_expected_frame_names(manifest):
    clip_frames = manifest.get("clip_frames")
    if not isinstance(clip_frames, dict):
        raise StrictFullRefError("strict fair manifest has no clip_frames mapping")
    expected = {}
    for clip, count in clip_frames.items():
        if not re.fullmatch(r"\d{3}", str(clip)):
            raise StrictFullRefError(f"invalid clip identifier in manifest: {clip!r}")
        if not isinstance(count, int) or count <= 0:
            raise StrictFullRefError(f"invalid frame count for clip {clip}: {count!r}")
        expected[str(clip)] = tuple(f"{index:08d}.png" for index in range(count))
    return dict(sorted(expected.items()))


def validate_strict_fair_testset(lq_root: Path, gt_root: Path, manifest):
    """Validate exact structure, bytes, decodability and geometry of fair_testset."""
    expected_names = _strict_expected_frame_names(manifest)
    expected_clips = tuple(expected_names)
    geometry = manifest.get("geometry")
    if geometry != {"width": 320, "height": 180, "channels": 3, "dtype": "uint8"}:
        raise StrictFullRefError(f"unexpected strict geometry declaration: {geometry!r}")

    records = {}
    for split, root in (("LQ", lq_root.resolve()), ("GT", gt_root.resolve())):
        if not root.is_dir() or root.is_symlink():
            raise StrictFullRefError(f"{split} root is missing, not a directory, or a symlink: {root}")
        entries = sorted(root.iterdir(), key=lambda item: item.name)
        actual_clips = tuple(item.name for item in entries)
        if actual_clips != expected_clips:
            raise StrictFullRefError(
                f"{split} clips differ: got {actual_clips}, expected {expected_clips}"
            )
        n_frames = 0
        for clip_dir in entries:
            if not clip_dir.is_dir() or clip_dir.is_symlink():
                raise StrictFullRefError(f"{split}/{clip_dir.name} is not a plain directory")
            children = sorted(clip_dir.iterdir(), key=lambda item: item.name)
            actual_names = tuple(item.name for item in children)
            if actual_names != expected_names[clip_dir.name]:
                missing = sorted(set(expected_names[clip_dir.name]) - set(actual_names))
                extra = sorted(set(actual_names) - set(expected_names[clip_dir.name]))
                raise StrictFullRefError(
                    f"{split}/{clip_dir.name} frame inventory differs; "
                    f"missing={missing[:5]}, extra={extra[:5]}"
                )
            for image_path in children:
                if image_path.is_symlink() or not image_path.is_file():
                    raise StrictFullRefError(f"not a plain image file: {image_path}")
                image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
                if image is None:
                    raise StrictFullRefError(f"unreadable image: {image_path}")
                if image.dtype != np.uint8 or image.shape != (180, 320, 3):
                    raise StrictFullRefError(
                        f"invalid image geometry/type at {image_path}: "
                        f"shape={image.shape}, dtype={image.dtype}"
                    )
                n_frames += 1
        expected_total = int(manifest.get("n_frames_per_split", -1))
        if n_frames != expected_total:
            raise StrictFullRefError(
                f"{split} contains {n_frames} frames, expected {expected_total}"
            )
        digest = strict_tree_digest(root)
        expected_digest = manifest.get(f"{split.lower()}_tree_sha256")
        if digest != expected_digest:
            raise StrictFullRefError(
                f"{split} tree hash mismatch: got {digest}, expected {expected_digest}"
            )
        records[split.lower()] = {
            "root": str(root),
            "n_clips": len(entries),
            "n_frames": n_frames,
            "tree_sha256": digest,
        }
    return {
        "schema": "strict-fair-validation-v1",
        "expected_keys": [
            [clip, Path(name).stem]
            for clip, names in expected_names.items()
            for name in names
        ],
        "splits": records,
    }


def index_restored_strict(results_root: Path, expected_keys, expected_size=(640, 368)):
    """Index a fresh inference tree and reject every extra/missing/duplicate frame."""
    if not results_root.is_dir() or results_root.is_symlink():
        raise StrictFullRefError(f"invalid restored root: {results_root}")
    expected = {tuple(key) for key in expected_keys}
    indexed = {}
    for path in sorted(results_root.rglob("*")):
        if path.is_dir():
            if path.is_symlink():
                raise StrictFullRefError(f"symlink directory in restored output: {path}")
            continue
        if path.is_symlink() or not path.is_file() or path.suffix.lower() != ".png":
            raise StrictFullRefError(f"unexpected restored artifact: {path}")
        key = (path.parent.name, path.stem)
        if key in indexed:
            raise StrictFullRefError(
                f"duplicate restored key {key}: {indexed[key]} and {path}"
            )
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise StrictFullRefError(f"unreadable restored image: {path}")
        width, height = expected_size
        if image.dtype != np.uint8 or image.shape != (height, width, 3):
            raise StrictFullRefError(
                f"invalid restored geometry/type at {path}: "
                f"shape={image.shape}, dtype={image.dtype}"
            )
        indexed[key] = path
    actual = set(indexed)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise StrictFullRefError(
            f"restored inventory differs; missing={missing[:5]}, extra={extra[:5]}"
        )
    return indexed


def require_finite_metrics(values, context):
    checked = {}
    for metric in STRICT_METRICS:
        try:
            value = float(values[metric])
        except (KeyError, TypeError, ValueError) as exc:
            raise StrictFullRefError(
                f"{context}: invalid {metric}={values.get(metric)!r}"
            ) from exc
        if not math.isfinite(value):
            raise StrictFullRefError(f"{context}: non-finite {metric}={value!r}")
        checked[metric] = value
    return checked


def strict_mean(values, context):
    values = [float(value) for value in values]
    if not values or any(not math.isfinite(value) for value in values):
        raise StrictFullRefError(f"{context}: empty or non-finite aggregation input")
    result = float(np.mean(values))
    if not math.isfinite(result):
        raise StrictFullRefError(f"{context}: non-finite aggregate")
    return result


def latest_checkpoint(models_dir: Path):
    """Devuelve el net_G_*.pth de mayor iteración en models_dir, o None."""
    if not models_dir.is_dir():
        return None
    best, best_it = None, -1
    for p in models_dir.glob("net_G_*.pth"):
        m = re.search(r"net_G_(\d+)\.pth", p.name)
        if m and int(m.group(1)) > best_it:
            best_it, best = int(m.group(1)), p
    return best


def autodetect_models(repo: Path):
    """baseline + finetune + scratch si existen."""
    models = {}
    base = repo / "OUTPUT" / "rrtn_reds_320x180" / "models" / "net_G_20000.pth"
    if base.is_file():
        models["baseline"] = base
    ft = latest_checkpoint(repo / "OUTPUT" / "finetune_fair_rrtn" / "models")
    if ft:
        models["finetune"] = ft
    sc = latest_checkpoint(repo / "OUTPUT" / "scratch_fair_rrtn" / "models")
    if sc:
        models["scratch"] = sc
    return models


def ensure_restore_config(repo: Path, eval_name: str):
    """restore.py abre configs/<name>.yaml; copiamos el base si no existe."""
    cfg_dir = repo / "configs"
    target = cfg_dir / f"{eval_name}.yaml"
    base = cfg_dir / "rrtn_reds_320x180.yaml"
    cfg = load_yaml(base)
    cfg["distributed"] = False
    # val en modo Film_dataset_1 (no online), texture_template neutralizado
    cfg["datasets"]["val"]["texture_template"] = "."
    cfg["datasets"]["val"].pop("dataset_class", None)
    with open(target, "w") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)
    return target


def run_restore(repo, python_exe, eval_name, checkpoint, lq_dir, save_place,
                temporal_length, stride, max_recursion, log_path):
    cmd = [
        python_exe, "VP_code/restore.py",
        "--name", eval_name,
        "--model_name", "rrtn",
        "--model_path_first", str(checkpoint),
        "--model_path_second", str(checkpoint),
        "--input_video_url", str(lq_dir),
        "--temporal_length", str(temporal_length),
        "--temporal_stride", str(stride),
        "--max_recursion", str(max_recursion),
        "--recursion_threshold", "999",  # con max_recursion=1 no hay recursión extra
        "--save_place", str(save_place),
    ]
    env = {**os.environ, "MKL_THREADING_LAYER": "GNU"}
    with open(log_path, "w", buffering=1) as fh:
        fh.write("Comando: " + " ".join(cmd) + "\n")
        proc = subprocess.run(cmd, cwd=str(repo), stdout=fh, stderr=subprocess.STDOUT, env=env)
    return proc.returncode


def central_frames(stems, n):
    """Devuelve el subconjunto de `stems` (ordenados) a MEDIR: si n>0 y hay más
    de n, toma los n del centro (contexto temporal a ambos lados); si no, todos."""
    stems = sorted(stems)
    if n and len(stems) > n:
        start = (len(stems) - n) // 2
        return set(stems[start:start + n])
    return set(stems)


def index_restored(results_root: Path):
    """Mapa (clip, frame_stem) -> path de los frames restaurados.
    restore.py conserva la extensión del input (png o jpg), así que indexamos
    por nombre SIN extensión para poder casar GT.png con salida.jpg."""
    idx = {}
    if not results_root.is_dir():
        return idx
    for p in results_root.rglob("*"):
        if p.suffix.lower() in (".png", ".jpg", ".jpeg") and p.is_file():
            idx[(p.parent.name, p.stem)] = p
    return idx


# --------------------------- métricas ---------------------------
class Metrics:
    def __init__(self, device):
        import lpips
        import piq
        self.device = device
        self.lpips = lpips.LPIPS(net="alex").to(device).eval()
        self.dists = piq.DISTS().to(device).eval()

    @staticmethod
    def _to_gray(img):
        if img.ndim == 3:
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return img

    def _t(self, gray):
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        return torch.tensor(rgb).permute(2, 0, 1).unsqueeze(0).float().to(self.device) / 255.0

    def compute(self, out_bgr, gt_bgr, *, allow_resize=True):
        if out_bgr.shape[:2] != gt_bgr.shape[:2]:
            if not allow_resize:
                raise StrictFullRefError(
                    "strict metric inputs must already share geometry: "
                    f"output={out_bgr.shape}, GT={gt_bgr.shape}"
                )
            gt_bgr = cv2.resize(
                gt_bgr,
                (out_bgr.shape[1], out_bgr.shape[0]),
                interpolation=cv2.INTER_AREA,
            )
        og, gg = self._to_gray(out_bgr), self._to_gray(gt_bgr)
        from skimage.metrics import structural_similarity
        mse = np.mean((og.astype(np.float32) - gg.astype(np.float32)) ** 2)
        psnr = float("inf") if mse == 0 else float(20 * np.log10(255.0 / np.sqrt(mse)))
        ssim = float(structural_similarity(og, gg, data_range=255))
        to, tg = self._t(og), self._t(gg)
        with torch.no_grad():
            lp = float(self.lpips(to * 2 - 1, tg * 2 - 1).item())
            ds = float(self.dists(to, tg).item())
        return {"PSNR": psnr, "SSIM": ssim, "LPIPS": lp, "DISTS": ds}


class NoRefMetrics:
    """Métricas SIN referencia (para cine real sin GT). Usa pyiqa.
    Direcciones: MUSIQ↑, CLIP-IQA↑ mejor alto; NIQE↓, BRISQUE↓ mejor bajo."""
    DIRECTION = {"MUSIQ": "up", "CLIPIQA": "up", "NIQE": "down", "BRISQUE": "down"}

    def __init__(self, device):
        import pyiqa
        self.device = device
        self.metrics = {}
        wanted = {"MUSIQ": "musiq", "NIQE": "niqe", "BRISQUE": "brisque", "CLIPIQA": "clipiqa"}
        for label, key in wanted.items():
            try:
                self.metrics[label] = pyiqa.create_metric(key, device=device)
            except Exception as exc:  # pragma: no cover
                print(f"[fair-eval] AVISO: no se pudo cargar métrica no-ref '{key}': {exc}")

    def compute(self, bgr):
        if bgr.ndim == 2:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t = torch.tensor(rgb).permute(2, 0, 1).unsqueeze(0).float().to(self.device) / 255.0
        out = {}
        for label, metric in self.metrics.items():
            try:
                with torch.no_grad():
                    out[label] = float(metric(t).item())
            except Exception:
                out[label] = None
        return out


def mean(vals):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return float(np.mean(vals)) if vals else None


def main():
    ap = argparse.ArgumentParser()
    paths = load_yaml(AUTOSEARCH_YAML)["paths"]
    project = Path(paths["project_root"])
    repo = Path(paths["rrtn_repo"])
    ap.add_argument("--lq", default=str(project / "dataset" / "fair_testset" / "LQ"))
    ap.add_argument("--gt", default=str(project / "dataset" / "fair_testset" / "GT"))
    ap.add_argument("--out", default=str(project / "metricas" / "fair_eval"))
    ap.add_argument("--models", nargs="*", default=None,
                    help="lista nombre=checkpoint; si se omite, autodetecta baseline/finetune/scratch")
    ap.add_argument("--temporal-length", type=int, default=15)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--max-recursion", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip-inference", action="store_true",
                    help="no reinferir; reutiliza resultados ya generados en --out")
    # --- no-reference (cine real sin GT) ---
    ap.add_argument("--noref-input", default=str(paths.get("benchmark_input", "")),
                    help="carpeta de escenas reales degradadas (sin GT) para métricas no-ref")
    ap.add_argument("--noref-exclude-prefix", default="000",
                    help="excluye escenas que empiezan por este prefijo (las 000_* son sintéticas)")
    ap.add_argument("--no-noref", action="store_true", help="no hacer la evaluación no-reference")
    ap.add_argument("--no-fullref", action="store_true", help="no hacer la evaluación full-reference")
    ap.add_argument("--eval-frames", type=int, default=0,
                    help="si >0 y la escena tiene MÁS frames que este número, mide solo "
                         "los N centrales (la inferencia usa todos los frames para tener "
                         "contexto temporal; el promedio de métricas se restringe al centro)")
    args = ap.parse_args()

    lq_dir, gt_dir, out_dir = Path(args.lq), Path(args.gt), Path(args.out)
    do_fullref = not args.no_fullref and gt_dir.is_dir()
    do_noref = not args.no_noref and bool(args.noref_input) and Path(args.noref_input).is_dir()
    if not do_fullref and not args.no_fullref:
        print(f"[fair-eval] AVISO: no existe GT ({gt_dir}); se omite full-reference. "
              "Genera el set con build_fair_testset.py")
    if not do_fullref and not do_noref:
        sys.exit("[error] nada que evaluar (ni full-ref ni no-ref). Revisa --gt / --noref-input.")
    out_dir.mkdir(parents=True, exist_ok=True)

    # modelos
    if args.models:
        models = {}
        for spec in args.models:
            name, _, ckpt = spec.partition("=")
            models[name] = Path(ckpt)
    else:
        models = autodetect_models(repo)
    if not models:
        sys.exit("[error] no hay modelos. Pasa --models nombre=ckpt o entrena finetune/scratch.")
    for name, ckpt in models.items():
        if not Path(ckpt).is_file():
            sys.exit(f"[error] checkpoint no existe para '{name}': {ckpt}")
    print("[fair-eval] Modelos a evaluar:")
    for n, c in models.items():
        print(f"   {n:10s} -> {c}")

    python_exe = load_yaml(AUTOSEARCH_YAML).get("models", {}).get("rrtn", {}).get(
        "python_executable", sys.executable)

    metrics_engine = {"fullref": None, "noref": None}

    # ===================== FULL-REFERENCE (set neutral con GT) =====================
    if do_fullref:
        gt_index = {}
        for clip_dir in sorted([d for d in gt_dir.iterdir() if d.is_dir()]):
            for f in clip_dir.glob("*.png"):
                gt_index[(clip_dir.name, f.stem)] = f  # stem: casa con salida .png/.jpg

        summaries = {}
        for name, ckpt in models.items():
            eval_name = f"faireval_{name}"
            save_place = out_dir / "inference"
            results_root = save_place / eval_name / f"test_results_{args.temporal_length}_rec{args.max_recursion}"

            if not args.skip_inference:
                ensure_restore_config(repo, eval_name)
                prev = save_place / eval_name
                if prev.exists():
                    import shutil
                    shutil.rmtree(prev)
                log_path = out_dir / f"infer_{name}.log"
                print(f"\n[fair-eval] (full-ref) Inferencia '{name}' ... (log: {log_path})")
                t0 = time.time()
                rc = run_restore(repo, python_exe, eval_name, ckpt, lq_dir, save_place,
                                 args.temporal_length, args.stride, args.max_recursion, log_path)
                if rc != 0:
                    print(f"[fair-eval] AVISO: restore.py rc={rc} para '{name}'. Ver {log_path}")
                print(f"[fair-eval] inferencia '{name}' en {time.time()-t0:.0f}s")

            restored = index_restored(results_root)
            if not restored:
                print(f"[fair-eval] AVISO: no se encontraron frames restaurados en {results_root}")
                continue

            if metrics_engine["fullref"] is None:
                dev = args.device if torch.cuda.is_available() else "cpu"
                metrics_engine["fullref"] = Metrics(dev)
            me = metrics_engine["fullref"]

            # selección de frames a medir por clip (N centrales si --eval-frames>0)
            stems_by_clip = {}
            for (clip, fname) in gt_index:
                stems_by_clip.setdefault(clip, []).append(fname)
            keep = {clip: central_frames(st, args.eval_frames)
                    for clip, st in stems_by_clip.items()}

            per_clip = {}
            for (clip, fname), gt_path in gt_index.items():
                if fname not in keep.get(clip, ()):
                    continue
                out_path = restored.get((clip, fname))
                if out_path is None:
                    continue
                out_img = cv2.imread(str(out_path))
                gt_img = cv2.imread(str(gt_path))
                if out_img is None or gt_img is None:
                    continue
                per_clip.setdefault(clip, []).append(me.compute(out_img, gt_img))

            clip_means = {clip: {k: mean([r[k] for r in rows]) for k in ("PSNR", "SSIM", "LPIPS", "DISTS")}
                          for clip, rows in per_clip.items()}
            overall = {k: mean([cm[k] for cm in clip_means.values()]) for k in ("PSNR", "SSIM", "LPIPS", "DISTS")}
            overall["n_clips"] = len(clip_means)
            overall["n_frames"] = sum(len(v) for v in per_clip.values())
            summaries[name] = overall
            print(f"[fair-eval] {name}: PSNR={overall['PSNR']:.3f} SSIM={overall['SSIM']:.4f} "
                  f"LPIPS={overall['LPIPS']:.4f} DISTS={overall['DISTS']:.4f} "
                  f"({overall['n_clips']} clips, {overall['n_frames']} frames)")

            with open(out_dir / f"per_scene_{name}.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["clip", "PSNR", "SSIM", "LPIPS", "DISTS"])
                for clip, cm in sorted(clip_means.items()):
                    w.writerow([clip, cm["PSNR"], cm["SSIM"], cm["LPIPS"], cm["DISTS"]])

        if summaries:
            cmp_csv = out_dir / "comparison.csv"
            with open(cmp_csv, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["model", "PSNR", "SSIM", "LPIPS", "DISTS", "n_clips", "n_frames"])
                for name, s in summaries.items():
                    w.writerow([name, s["PSNR"], s["SSIM"], s["LPIPS"], s["DISTS"], s["n_clips"], s["n_frames"]])

            base = summaries.get("baseline")
            print("\n" + "=" * 78)
            print("TABLA FULL-REFERENCE — set Fix B (degradación neutral, REDS held-out)")
            print("PSNR↑ SSIM↑ mejor alto | LPIPS↓ DISTS↓ mejor bajo")
            print("=" * 78)
            print(f"{'modelo':12s} {'PSNR':>8s} {'SSIM':>8s} {'LPIPS':>8s} {'DISTS':>8s}")
            print("-" * 78)
            md = ["| modelo | PSNR↑ | SSIM↑ | LPIPS↓ | DISTS↓ |", "|---|---|---|---|---|"]
            for name, s in summaries.items():
                print(f"{name:12s} {s['PSNR']:8.3f} {s['SSIM']:8.4f} {s['LPIPS']:8.4f} {s['DISTS']:8.4f}")
                mdrow = f"| {name} | {s['PSNR']:.3f} | {s['SSIM']:.4f} | {s['LPIPS']:.4f} | {s['DISTS']:.4f} |"
                if base and name != "baseline":
                    dp, dsm = s["PSNR"] - base["PSNR"], s["SSIM"] - base["SSIM"]
                    dl, dd = s["LPIPS"] - base["LPIPS"], s["DISTS"] - base["DISTS"]
                    print(f"{'  Δ vs base':12s} {dp:+8.3f} {dsm:+8.4f} {dl:+8.4f} {dd:+8.4f}  "
                          f"(LPIPS/DISTS negativos = mejora)")
                    mdrow = (f"| {name} | {s['PSNR']:.3f} ({dp:+.3f}) | {s['SSIM']:.4f} ({dsm:+.4f}) | "
                             f"{s['LPIPS']:.4f} ({dl:+.4f}) | {s['DISTS']:.4f} ({dd:+.4f}) |")
                md.append(mdrow)
            print("=" * 78)
            with open(out_dir / "comparison.md", "w") as fh:
                fh.write("# Comparación full-reference (Fix B: degradación neutral, REDS held-out)\n\n")
                fh.write("PSNR↑ SSIM↑ mejor alto · LPIPS↓ DISTS↓ mejor bajo. "
                         "Entre paréntesis, Δ vs baseline (negativo en LPIPS/DISTS = mejora).\n\n")
                fh.write("\n".join(md) + "\n")
            print(f"[fair-eval] full-ref CSV: {cmp_csv}  | MD: {out_dir/'comparison.md'}")
        else:
            print("[fair-eval] AVISO: full-reference sin resultados.")

    # ===================== NO-REFERENCE (cine real sin GT) =====================
    if do_noref:
        noref_input = Path(args.noref_input)
        real_scenes = sorted([d.name for d in noref_input.iterdir()
                              if d.is_dir() and not d.name.startswith(args.noref_exclude_prefix)])
        if not real_scenes:
            print(f"[fair-eval] AVISO: sin escenas reales en {noref_input} "
                  f"(excluyendo {args.noref_exclude_prefix}*); se omite no-reference.")
        else:
            print(f"\n[fair-eval] No-reference sobre escenas reales: {real_scenes}")
            dev = args.device if torch.cuda.is_available() else "cpu"
            nr = NoRefMetrics(dev)
            metrics_engine["noref"] = nr
            labels = [l for l in NoRefMetrics.DIRECTION if l in nr.metrics]
            nr_summaries = {}
            for name, ckpt in models.items():
                eval_name = f"noref_{name}"
                save_place = out_dir / "inference_noref"
                results_root = save_place / eval_name / f"test_results_{args.temporal_length}_rec{args.max_recursion}"
                if not args.skip_inference:
                    ensure_restore_config(repo, eval_name)
                    prev = save_place / eval_name
                    if prev.exists():
                        import shutil
                        shutil.rmtree(prev)
                    log_path = out_dir / f"infer_noref_{name}.log"
                    print(f"\n[fair-eval] (no-ref) Inferencia '{name}' ... (log: {log_path})")
                    t0 = time.time()
                    rc = run_restore(repo, python_exe, eval_name, ckpt, noref_input, save_place,
                                     args.temporal_length, args.stride, args.max_recursion, log_path)
                    if rc != 0:
                        print(f"[fair-eval] AVISO: restore.py rc={rc} (no-ref '{name}')")
                    print(f"[fair-eval] inferencia no-ref '{name}' en {time.time()-t0:.0f}s")

                restored = index_restored(results_root)
                if not restored:
                    print(f"[fair-eval] AVISO: sin frames restaurados (no-ref) en {results_root}")
                    continue
                # frames a medir por escena (N centrales si --eval-frames>0)
                stems_by_scene = {}
                for (clip, fname) in restored:
                    if clip in real_scenes:
                        stems_by_scene.setdefault(clip, []).append(fname)
                keep = {clip: central_frames(st, args.eval_frames)
                        for clip, st in stems_by_scene.items()}

                per_clip = {}
                for (clip, fname), p in restored.items():
                    if clip not in real_scenes:
                        continue
                    if fname not in keep.get(clip, ()):
                        continue
                    img = cv2.imread(str(p))
                    if img is None:
                        continue
                    per_clip.setdefault(clip, []).append(nr.compute(img))
                if not per_clip:
                    print(f"[fair-eval] AVISO: no-ref '{name}' sin frames de escenas reales")
                    continue
                clip_means = {clip: {k: mean([r.get(k) for r in rows]) for k in labels}
                              for clip, rows in per_clip.items()}
                overall = {k: mean([cm[k] for cm in clip_means.values()]) for k in labels}
                overall["n_clips"] = len(clip_means)
                overall["n_frames"] = sum(len(v) for v in per_clip.values())
                nr_summaries[name] = overall
                with open(out_dir / f"per_scene_noref_{name}.csv", "w", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow(["clip"] + labels)
                    for clip, cm in sorted(clip_means.items()):
                        w.writerow([clip] + [cm[k] for k in labels])
                print(f"[fair-eval] {name} (no-ref): " +
                      "  ".join(f"{k}={overall[k]:.3f}" for k in labels if overall[k] is not None))

            if nr_summaries:
                sym = {l: ("↑" if NoRefMetrics.DIRECTION[l] == "up" else "↓") for l in labels}
                cmp_csv_nr = out_dir / "comparison_noref.csv"
                with open(cmp_csv_nr, "w", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow(["model"] + labels + ["n_clips", "n_frames"])
                    for name, s in nr_summaries.items():
                        w.writerow([name] + [s.get(k) for k in labels] + [s["n_clips"], s["n_frames"]])
                base = nr_summaries.get("baseline")
                print("\n" + "=" * 78)
                print("TABLA NO-REFERENCE — cine real (sin GT)")
                print("  ".join(f"{l}{sym[l]}" for l in labels) + "   (↑ alto mejor · ↓ bajo mejor)")
                print("=" * 78)
                md = ["| modelo | " + " | ".join(f"{l}{sym[l]}" for l in labels) + " |",
                      "|" + "---|" * (len(labels) + 1)]
                for name, s in nr_summaries.items():
                    print(f"{name:12s} " + "  ".join(
                        f"{l}={s.get(l):.3f}" if s.get(l) is not None else f"{l}=NA" for l in labels))
                    if base and name != "baseline":
                        cells = []
                        for l in labels:
                            v, b = s.get(l), base.get(l)
                            cells.append(f"{v:.3f} ({v-b:+.3f})" if (v is not None and b is not None) else "-")
                    else:
                        cells = [f"{s.get(l):.3f}" if s.get(l) is not None else "-" for l in labels]
                    md.append(f"| {name} | " + " | ".join(cells) + " |")
                print("=" * 78)
                with open(out_dir / "comparison_noref.md", "w") as fh:
                    fh.write("# Comparación no-reference (cine real sin GT)\n\n")
                    fh.write("MUSIQ/CLIPIQA ↑ mejor alto · NIQE/BRISQUE ↓ mejor bajo. "
                             "Entre paréntesis, Δ vs baseline.\n\n")
                    fh.write("\n".join(md) + "\n")
                print(f"[fair-eval] no-ref CSV: {cmp_csv_nr}  | MD: {out_dir/'comparison_noref.md'}")
            else:
                print("[fair-eval] AVISO: no-reference sin resultados.")


if __name__ == "__main__":
    main()
