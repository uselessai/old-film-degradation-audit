#!/usr/bin/env python
"""
Fix B — Set de evaluación JUSTO con referencia (full-reference).

Ver documentacion/13-diagnostico-y-fixes-comparacion-justa.md

Problema: el benchmark actual mide PSNR/SSIM/LPIPS sobre UNA sola escena, y una
de sus variantes (000_RRTN) está degradada con el propio pipeline del baseline
(ventaja de local). No se puede publicar con eso.

Solución: coger clips REDS HELD-OUT (de val/, no vistos en train) y degradarlos
con una degradación NEUTRAL autocontenida —independiente tanto de la interfaz
como del pipeline de RRTN— para que ningún modelo juegue en casa. Así la
comparación mide GENERALIZACIÓN a degradación no vista, que es lo que importa.

Genera:
    dataset/fair_testset/GT/<clip>/<frame>.png   (limpio en B/N, target)
    dataset/fair_testset/LQ/<clip>/<frame>.png   (degradado neutral, input)

Uso:
    python build_fair_testset.py --num-clips 12
    python build_fair_testset.py --num-clips 20 --max-frames 60

La degradación es determinista por clip (semilla) => 100% reproducible.
"""
import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
import yaml

HERRAMIENTAS = Path(__file__).resolve().parent
AUTOSEARCH_YAML = HERRAMIENTAS / "autosearch.yaml"


def clip_seed(name: str) -> int:
    return int(hashlib.sha256(name.encode()).hexdigest(), 16) % (2**31)


def neutral_degrade_frame(gray: np.ndarray, params: dict, rng: np.random.Generator) -> np.ndarray:
    """Degradación NEUTRAL: grises -> blur -> ruido -> viñeta -> rayas -> JPEG.
    Deliberadamente clásica/fotométrica, distinta de interfaz y de noise_data."""
    h, w = gray.shape[:2]
    img = gray.astype(np.float32)

    # 1) blur gaussiano isótropo (coherente en el clip)
    k = params["blur_kernel"]
    if k >= 3:
        img = cv2.GaussianBlur(img, (k, k), params["blur_sigma"])

    # 2) leve contraste/brillo
    img = np.clip((img - 128.0) * params["contrast"] + 128.0 + params["brightness"], 0, 255)

    # 3) ruido gaussiano aditivo (per-frame, jitter ligero alrededor de la base)
    noise_std = params["noise_std"] * (1.0 + rng.uniform(-0.1, 0.1))
    img = img + rng.normal(0, noise_std, img.shape).astype(np.float32)
    img = np.clip(img, 0, 255)

    # 4) viñeta radial estática
    img = img * params["vignette_mask"]
    img = np.clip(img, 0, 255)

    # 5) rayas verticales finas estáticas (deterministas por clip)
    for x in params["scratch_cols"]:
        xx = int(x) % w
        intensity = params["scratch_intensity"]
        img[:, xx] = np.clip(img[:, xx] * (1.0 - intensity), 0, 255)

    img = img.astype(np.uint8)

    # 6) compresión JPEG
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), params["jpeg_q"]])
    if ok:
        img = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)

    return img


# E7 (robustez del benchmark): variantes de severidad del test set.
# v1 = original (default, INTACTO) · v2 = más blur/ruido · v3 = más compresión.
VARIANTES = {
    "v1": {},
    "v2": {"blur_lo": 7, "blur_hi": 14, "sigma": (1.5, 3.0), "noise": (12.0, 25.0)},
    "v3": {"jpeg": (10, 30)},
}


def sample_clip_params(seed: int, h: int, w: int, variant: str = "v1") -> dict:
    v = VARIANTES[variant]
    rng = np.random.default_rng(seed)
    k = int(rng.integers(v.get("blur_lo", 3), v.get("blur_hi", 8))) | 1  # kernel impar
    # viñeta
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = h / 2.0, w / 2.0
    dist = np.sqrt(((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2)
    strength = float(rng.uniform(0.15, 0.40))
    mask = 1.0 - strength * np.clip(dist - 0.4, 0, None)
    mask = np.clip(mask, 0.4, 1.0)
    n_scratch = int(rng.integers(1, 4))
    sig_lo, sig_hi = v.get("sigma", (0.5, 1.6))
    noi_lo, noi_hi = v.get("noise", (4.0, 12.0))
    jq_lo, jq_hi = v.get("jpeg", (30, 70))
    return {
        "blur_kernel": k,
        "blur_sigma": float(rng.uniform(sig_lo, sig_hi)),
        "contrast": float(rng.uniform(0.80, 0.98)),
        "brightness": float(rng.uniform(-12, 8)),
        "noise_std": float(rng.uniform(noi_lo, noi_hi)),
        "vignette_mask": mask,
        "scratch_cols": [int(rng.integers(0, w)) for _ in range(n_scratch)],
        "scratch_intensity": float(rng.uniform(0.3, 0.7)),
        "jpeg_q": int(rng.integers(jq_lo, jq_hi)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=None, help="raíz REDS val (default: clean_source_dataset/val)")
    ap.add_argument("--out", default=None, help="salida (default: dataset/fair_testset)")
    ap.add_argument("--num-clips", type=int, default=12)
    ap.add_argument("--max-frames", type=int, default=0, help="0 = todos los frames del clip")
    ap.add_argument("--variant", default="v1", choices=sorted(VARIANTES),
                    help="severidad E7: v1=original, v2=+blur/ruido, v3=+compresión")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(AUTOSEARCH_YAML))
    paths = cfg["paths"]
    source = Path(args.source) if args.source else Path(paths["clean_source_dataset"]) / "val"
    sufijo = "fair_testset" if args.variant == "v1" else f"fair_testset_{args.variant}"
    out_root = Path(args.out) if args.out else Path(paths["project_root"]) / "dataset" / sufijo

    if not source.is_dir():
        raise SystemExit(f"[error] fuente no encontrada: {source}")

    clips = sorted([d for d in source.iterdir() if d.is_dir()])[: args.num_clips]
    if not clips:
        raise SystemExit(f"[error] no hay clips en {source}")

    (out_root / "GT").mkdir(parents=True, exist_ok=True)
    (out_root / "LQ").mkdir(parents=True, exist_ok=True)

    total = 0
    for clip in clips:
        frames = sorted([f for f in clip.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg")])
        if args.max_frames > 0:
            frames = frames[: args.max_frames]
        if not frames:
            continue
        sample = cv2.imread(str(frames[0]))
        h, w = sample.shape[:2]
        params = sample_clip_params(clip_seed(clip.name), h, w, args.variant)
        rng = np.random.default_rng(clip_seed(clip.name) ^ 0xABCDEF)

        gt_dir = out_root / "GT" / clip.name
        lq_dir = out_root / "LQ" / clip.name
        gt_dir.mkdir(parents=True, exist_ok=True)
        lq_dir.mkdir(parents=True, exist_ok=True)

        for f in frames:
            color = cv2.imread(str(f))
            if color is None:
                continue
            gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
            lq = neutral_degrade_frame(gray, params, rng)
            # guardamos en 3 canales (gris replicado) para máxima compatibilidad
            gt3 = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            lq3 = cv2.cvtColor(lq, cv2.COLOR_GRAY2BGR)
            cv2.imwrite(str(gt_dir / f"{f.stem}.png"), gt3)
            cv2.imwrite(str(lq_dir / f"{f.stem}.png"), lq3)
            total += 1
        print(f"[fair-testset] {clip.name}: {len(frames)} frames  (jpeg_q={params['jpeg_q']}, "
              f"blur_k={params['blur_kernel']}, noise={params['noise_std']:.1f})")

    print(f"\n[fair-testset] Listo. {len(clips)} clips, {total} frames.")
    print(f"  GT (limpio B/N): {out_root / 'GT'}")
    print(f"  LQ (degradado neutral): {out_root / 'LQ'}")
    print("\nSiguiente paso: inferir con cada modelo sobre LQ/ y medir contra GT/")
    print("  (PSNR/SSIM/LPIPS/DISTS). Esta degradación NO es ni de la interfaz ni")
    print("  de RRTN -> es una prueba justa de generalización para ambos.")


if __name__ == "__main__":
    main()
