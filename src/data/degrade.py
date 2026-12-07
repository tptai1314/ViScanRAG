"""Generate reproducible Mild and Severe scan degradations from clean page images.

Uses OpenCV + Augraphy (with graceful OpenCV fallback if Augraphy is unavailable)
under deterministic per-page seeding for full reproducibility.

Usage:
    python -m src.data.degrade --config configs/experiment.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from tqdm import tqdm

try:
    from augraphy import AugraphyPipeline, LightingGradient, ShadowCast

    HAS_AUGRAPHY = True
except Exception:
    HAS_AUGRAPHY = False


def load_config(config_path: str | Path) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def deterministic_seed(base_seed: int, key: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def _downscale_and_restore(
    img: np.ndarray, clean_dpi: int, target_dpi: int
) -> np.ndarray:
    """Simulate lower scanner DPI while keeping original canvas resolution."""
    if target_dpi >= clean_dpi:
        return img
    scale = target_dpi / float(clean_dpi)
    h, w = img.shape[:2]
    low_w = max(1, int(round(w * scale)))
    low_h = max(1, int(round(h * scale)))
    down = cv2.resize(img, (low_w, low_h), interpolation=cv2.INTER_AREA)
    up = cv2.resize(down, (w, h), interpolation=cv2.INTER_LINEAR)
    return up


def _rotate_image(img: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)
    mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(
        img,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(245, 245, 245),
    )


def _jpeg_compress(img: np.ndarray, quality: int) -> np.ndarray:
    ok, enc = cv2.imencode(
        ".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    )
    if not ok:
        return img
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def _add_gaussian_noise(
    img: np.ndarray, sigma: float, rng: np.random.Generator
) -> np.ndarray:
    noise = rng.normal(0.0, sigma, size=img.shape).astype(np.float32)
    noisy = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return noisy


def _add_shadow_gradient_cv(
    img: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Fallback directional lighting/shadow gradient simulating phone capture."""
    h, w = img.shape[:2]
    axis = rng.choice(["x", "y"])
    if axis == "x":
        grad = np.linspace(
            rng.uniform(0.62, 0.78), rng.uniform(0.98, 1.05), w, dtype=np.float32
        )
        if rng.random() < 0.5:
            grad = grad[::-1]
        mask = np.tile(grad[None, :, None], (h, 1, 1))
    else:
        grad = np.linspace(
            rng.uniform(0.62, 0.78), rng.uniform(0.98, 1.05), h, dtype=np.float32
        )
        if rng.random() < 0.5:
            grad = grad[::-1]
        mask = np.tile(grad[:, None, None], (1, w, 1))
    return np.clip(img.astype(np.float32) * mask, 0, 255).astype(np.uint8)


def degrade_mild(
    img: np.ndarray, clean_dpi: int, mild_cfg: dict[str, Any], seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    target_dpi = int(mild_cfg.get("target_dpi", 135))
    max_rot = float(mild_cfg.get("max_rotation_deg", 3.0))
    jpeg_q = int(mild_cfg.get("jpeg_quality", 60))

    out = _downscale_and_restore(img, clean_dpi, target_dpi)
    angle = float(rng.uniform(-max_rot, max_rot))
    out = _rotate_image(out, angle)
    out = _jpeg_compress(out, jpeg_q)
    return out


def degrade_severe(
    img: np.ndarray, clean_dpi: int, severe_cfg: dict[str, Any], seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    random.seed(seed)
    np.random.seed(seed)

    target_dpi = int(severe_cfg.get("target_dpi", 80))
    max_rot = float(severe_cfg.get("max_rotation_deg", 7.0))
    blur_k = int(severe_cfg.get("gaussian_blur_kernel", 3))
    if blur_k % 2 == 0:
        blur_k += 1
    noise_sigma = float(severe_cfg.get("noise_sigma", 14.0))
    jpeg_q = int(severe_cfg.get("jpeg_quality", 35))

    out = _downscale_and_restore(img, clean_dpi, target_dpi)
    out = cv2.GaussianBlur(out, (blur_k, blur_k), 0)

    angle = float(rng.uniform(-max_rot, max_rot))
    out = _rotate_image(out, angle)

    if HAS_AUGRAPHY:
        try:
            pipeline = AugraphyPipeline(
                post_phase=[
                    LightingGradient(
                        light_position=None,
                        direction=None,
                        max_brightness=240,
                        min_brightness=120,
                        mode="gaussian",
                        transparency=0.45,
                        p=0.8,
                    ),
                    ShadowCast(
                        shadow_side="random",
                        shadow_vertices_range=(2, 3),
                        shadow_width_range=(0.4, 0.7),
                        shadow_height_range=(0.4, 0.7),
                        shadow_color=(30, 30, 30),
                        shadow_opacity_range=(0.35, 0.55),
                        p=0.7,
                    ),
                ]
            )
            out = pipeline.augment(out)["output"]
        except Exception:
            out = _add_shadow_gradient_cv(out, rng)
    else:
        out = _add_shadow_gradient_cv(out, rng)

    out = _add_gaussian_noise(out, noise_sigma, rng)
    out = _jpeg_compress(out, jpeg_q)
    return out


def run_degradation(cfg: dict[str, Any], seeds: list[int] | None = None) -> None:
    primary_seed = int(cfg.get("seed", 42))
    seed_list = seeds or [int(s) for s in cfg.get("degradation", {}).get("seeds", [primary_seed])]
    clean_dpi = int(cfg["rendering"]["clean_dpi"])
    pages_root = Path(cfg["paths"]["pages_dir"])
    clean_dir = pages_root / "clean"

    clean_images = sorted(clean_dir.glob("*/*.png")) + sorted(
        clean_dir.glob("*/*.jpg")
    )
    if not clean_images:
        print(f"[WARN] No clean page images found under {clean_dir}.")
        return

    for base_seed in seed_list:
        suffix = "" if base_seed == primary_seed else f"_s{base_seed}"
        mild_dir = pages_root / f"mild{suffix}"
        severe_dir = pages_root / f"severe{suffix}"
        print(
            f"[INFO] Seed={base_seed}: generating Mild -> {mild_dir} & Severe -> {severe_dir} "
            f"for {len(clean_images)} pages (Augraphy={'ON' if HAS_AUGRAPHY else 'OFF/OpenCV'})"
        )

        for img_path in tqdm(clean_images, desc=f"Degrading [seed={base_seed}]"):
            rel = img_path.relative_to(clean_dir)
            mild_out = mild_dir / rel
            severe_out = severe_dir / rel
            if mild_out.exists() and severe_out.exists():
                continue

            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is None:
                print(f"[WARN] Could not read {img_path}, skipping.")
                continue

            mild_out.parent.mkdir(parents=True, exist_ok=True)
            severe_out.parent.mkdir(parents=True, exist_ok=True)

            seed_mild = deterministic_seed(base_seed, f"mild:{rel.as_posix()}")
            seed_severe = deterministic_seed(base_seed, f"severe:{rel.as_posix()}")

            img_mild = degrade_mild(img, clean_dpi, cfg["degradation"]["mild"], seed_mild)
            img_severe = degrade_severe(
                img, clean_dpi, cfg["degradation"]["severe"], seed_severe
            )

            cv2.imwrite(str(mild_out), img_mild)
            cv2.imwrite(str(severe_out), img_severe)

        print(f"[DONE] Saved seed={base_seed}: Mild -> {mild_dir} and Severe -> {severe_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Mild and Severe degraded images.")
    parser.add_argument(
        "--config", default="configs/experiment.yaml", help="Path to YAML config."
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Optional seed list override (defaults to degradation.seeds in config).",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_degradation(cfg, seeds=args.seeds)


if __name__ == "__main__":
    main()
