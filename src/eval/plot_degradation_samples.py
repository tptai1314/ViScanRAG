"""Generate a 4x3 visual inspection grid comparing Clean, Mild, and Severe degradations.

Selects one representative image from each of the 4 published benchmarks
(ViOCRVQA, ViInfographicVQA, ViTextVQA, ViDoRe DocVQA) and saves a 300 DPI
figure to results/figures/degradation_samples.png.

Usage:
    python -m src.eval.plot_degradation_samples --config configs/experiment.yaml
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml
from PIL import Image


DATASET_ORDER = [
    ("viocrvqa", "ViOCRVQA\n(Typography)"),
    ("viinfographicvqa", "ViInfographicVQA\n(Charts & Layout)"),
    ("vitextvqa", "ViTextVQA\n(Scene Text)"),
    ("vidore_infovqa_en", "ViDoRe InfoVQA\n(EN Control)"),
]

LEVEL_TITLES = [
    ("clean", "Clean (Original / 200 DPI)"),
    ("mild", "Mild (135 DPI, ±3°, JPEG 60%)"),
    ("severe", "Severe (80 DPI, Blur, ±7°, Noise + Shadow)"),
]


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def pick_representative_images(corpus_csv: Path) -> dict[str, Path]:
    """Pick one reasonably proportioned (non-extreme aspect ratio) image per dataset."""
    candidates: dict[str, list[tuple[float, Path]]] = {ds: [] for ds, _ in DATASET_ORDER}
    with open(corpus_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ds = row["source_dataset"]
            if ds not in candidates:
                continue
            w = max(1, int(row["width"]))
            h = max(1, int(row["height"]))
            ratio = max(w / h, h / w)
            candidates[ds].append((ratio, Path(row["clean_image"])))

    picked: dict[str, Path] = {}
    for ds, items in candidates.items():
        if not items:
            continue
        # Prefer aspect ratios close to 1.0–1.5 for clean visual display
        items.sort(key=lambda x: abs(x[0] - 1.25))
        picked[ds] = items[0][1]
    return picked


def plot_grid(cfg: dict[str, Any], out_path: Path) -> None:
    pages_root = Path(cfg["paths"]["pages_dir"])
    clean_root = pages_root / "clean"
    corpus_csv = Path(cfg["paths"]["corpus_file"])

    picked = pick_representative_images(corpus_csv)
    fig, axes = plt.subplots(
        nrows=len(DATASET_ORDER),
        ncols=len(LEVEL_TITLES),
        figsize=(12.5, 13.5),
        dpi=300,
    )

    for r_idx, (ds_key, ds_label) in enumerate(DATASET_ORDER):
        clean_img_path = picked.get(ds_key)
        if clean_img_path is None:
            continue
        rel = clean_img_path.relative_to(clean_root)

        for c_idx, (lvl_key, lvl_title) in enumerate(LEVEL_TITLES):
            ax = axes[r_idx, c_idx]
            img_path = pages_root / lvl_key / rel
            if img_path.exists():
                with Image.open(img_path) as im:
                    ax.imshow(im.convert("RGB"))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#CCCCCC")
                spine.set_linewidth(0.8)

            if r_idx == 0:
                ax.set_title(lvl_title, fontsize=11, fontweight="bold", pad=8)
            if c_idx == 0:
                ax.set_ylabel(
                    ds_label,
                    fontsize=10.5,
                    fontweight="bold",
                    rotation=90,
                    labelpad=10,
                )

    fig.suptitle(
        "ViScanRAG Controlled Scan Degradation Across 4 Published Benchmarks (seed=42)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.965])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[DONE] Saved degradation comparison grid -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Clean/Mild/Severe sample grid.")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument(
        "--out", default="results/figures/degradation_samples.png"
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    plot_grid(cfg, Path(args.out))


if __name__ == "__main__":
    main()
