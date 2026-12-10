"""Generate Figure 1 (ViScanRAG System Architecture) and Figure 5 (Qualitative Case Study).

Sized and styled for Springer LNCS (12.2 cm text width), 100% programmatically rendered
vector PDFs with visual separation between ViScanRAG benchmark protocol components
(solid borders) and off-the-shelf models/fusion baselines (dashed borders).

Usage:
    python -m src.eval.plot_architecture_and_cases --config configs/experiment.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from PIL import Image


def _draw_box(
    ax: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str = "",
    facecolor: str = "#F4F7FA",
    edgecolor: str = "#1B365D",
    title_color: str = "#1B365D",
    lw: float = 1.15,
    ls: str = "-",
    title_size: float = 7.8,
    body_size: float = 6.5,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.014",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=ls,
        zorder=2,
    )
    ax.add_patch(patch)
    if body:
        title_y = y + h * (0.86 if h > 0.45 else 0.74)
        body_y = y + h * (0.43 if h > 0.45 else 0.34)
        ax.text(
            x + w / 2,
            title_y,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=3,
        )
        ax.text(
            x + w / 2,
            body_y,
            body,
            ha="center",
            va="center",
            fontsize=body_size,
            color="#222222",
            linespacing=1.28 if h > 0.45 else 1.20,
            zorder=3,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=3,
        )


def _arrow(
    ax: Any,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#334E68",
    ls: str = "-",
    lw: float = 1.15,
) -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=lw,
            linestyle=ls,
            shrinkA=0,
            shrinkB=0,
            mutation_scale=9.0,
        ),
        zorder=5,
    )


def _pill(ax: Any, x: float, y: float, text: str, color: str = "#334E68", fc: str = "#FFFFFF", ec: str = "#CBD5E1", fs: float = 5.8) -> None:
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight="bold",
        color=color,
        linespacing=1.08,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=fc, edgecolor=ec, linewidth=0.65),
        zorder=6,
    )


def plot_fig1_architecture(out_dirs: list[Path]) -> None:
    fig, ax = plt.subplots(figsize=(10.4, 4.35), dpi=300)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Stage header badges along top
    headers = [
        (0.088, "1. Benchmark Corpus", "#1A365D"),
        (0.285, "2. Capture Degradation", "#334E68"),
        (0.524, "3. Retrieval & Fusion", "#334E68"),
        (0.750, "4. Fixed Generator", "#744210"),
        (0.925, "5. Held-Out Test Eval", "#22543D"),
    ]
    for hx, htxt, hcol in headers:
        ax.text(hx, 0.955, htxt, ha="center", va="center", fontsize=7.8, fontweight="bold", color=hcol)

    # Subtle shaded container for Stage 2 and Stage 3 (Stage 3 cleanly encloses purple fusion bracket)
    for gx, gy, gw, gh, gfc, gec in [
        (0.218, 0.10, 0.135, 0.81, "#F8FAFC", "#CBD5E1"),
        (0.410, 0.10, 0.228, 0.81, "#F8FAFC", "#CBD5E1"),
    ]:
        ax.add_patch(
            FancyBboxPatch(
                (gx, gy), gw, gh,
                boxstyle="round,pad=0.008,rounding_size=0.015",
                facecolor=gfc, edgecolor=gec, linewidth=0.75, linestyle=":", zorder=1,
            )
        )

    # Column 1: Benchmark Corpus (solid border -> ViScanRAG protocol)
    _draw_box(
        ax, 0.008, 0.10, 0.160, 0.81,
        "Official Test Splits\n(seed = 42)",
        "• ViOCRVQA† (VI)\n  300 imgs / 150 QA\n• ViInfoVQA (VI)\n  192 imgs / 150 QA\n• ViTextVQA (VI)\n  300 imgs / 150 QA\n• ViDoRe InfoVQA (EN)\n  300 imgs / 150 QA\n\nTotal: 1,092 imgs\n600 QA (180 Dev / 420 Test)\nWithin-dataset pools",
        facecolor="#EBF4FF", edgecolor="#2B6CB0", title_color="#1A365D",
        lw=1.35, ls="-", title_size=7.3, body_size=6.1,
    )

    # Column 2: Capture Degradation (solid borders -> ViScanRAG protocol)
    _draw_box(
        ax, 0.226, 0.67, 0.119, 0.21,
        "Clean (1.00×)", "Original test raster\n(no noise)",
        facecolor="#E6FFFA", edgecolor="#2C7A7B", title_color="#234E52",
        lw=1.25, ls="-", title_size=7.1, body_size=6.0,
    )
    _draw_box(
        ax, 0.226, 0.40, 0.119, 0.21,
        "Mild (0.675×)", "0.675× scale,\nskew ±3°, Q=60",
        facecolor="#FEFCBF", edgecolor="#B7791F", title_color="#744210",
        lw=1.25, ls="-", title_size=7.1, body_size=6.0,
    )
    _draw_box(
        ax, 0.226, 0.13, 0.119, 0.21,
        "Severe (0.40×)", "0.40×, 3×3 blur,\n±7°, shadow, Q=35",
        facecolor="#FED7D7", edgecolor="#C53030", title_color="#742A2A",
        lw=1.25, ls="-", title_size=7.1, body_size=6.0,
    )

    # Clean single arrow Col 1 -> Col 2 container
    _arrow(ax, 0.174, 0.505, 0.212, 0.505, color="#334E68")
    _pill(ax, 0.193, 0.575, "Pages")

    # Column 3: Retrieval & Fusion (dashed borders -> off-the-shelf / training-free)
    _draw_box(
        ax, 0.418, 0.72, 0.194, 0.165,
        "Legacy OCR: P1 & P2a",
        "P1 PaddleOCR → BGE-M3 & B0 BM25\nP2a Docling (RapidOCR) → BGE-M3",
        facecolor="#FFF5F0", edgecolor="#D55E00", title_color="#9C4221",
        lw=1.15, ls="--", title_size=7.1, body_size=6.0,
    )
    _draw_box(
        ax, 0.418, 0.52, 0.194, 0.165,
        "VLM-OCR: P2b",
        "Qwen2.5-VL-3B (4-bit, 768px)\n→ BGE-M3, B0 BM25 & NoDiac.",
        facecolor="#FFFBEB", edgecolor="#D69E2E", title_color="#744210",
        lw=1.15, ls="--", title_size=7.1, body_size=6.0,
    )
    _draw_box(
        ax, 0.418, 0.32, 0.194, 0.165,
        "OCR-Free Visual: P3",
        "ColQwen2.5-v0.2 (4-bit NF4)\n→ Patch Multi-Vector MaxSim",
        facecolor="#E6FFFA", edgecolor="#009E73", title_color="#22543D",
        lw=1.15, ls="--", title_size=7.1, body_size=6.0,
    )
    _draw_box(
        ax, 0.418, 0.12, 0.194, 0.165,
        "Training-Free Fusion (P2b + P3)",
        "Score: F-MM, F-Z (CombSUM)\nRank: RRF-Fix/Ora/Adp (Dev-tuned)",
        facecolor="#F3E8FF", edgecolor="#6B46C1", title_color="#44337A",
        lw=1.15, ls="--", title_size=6.8, body_size=6.0,
    )

    # Clean single arrow Col 2 container -> Col 3 container
    _arrow(ax, 0.359, 0.505, 0.404, 0.505, color="#334E68")
    _pill(ax, 0.381, 0.585, "Degraded\nImages")

    # Dedicated Purple Dashed Bracket enclosed INSIDE Stage 3 container (x=0.630)
    ax.plot([0.617, 0.630], [0.602, 0.602], color="#6B46C1", lw=1.15, ls="--", zorder=4)
    ax.plot([0.617, 0.630], [0.402, 0.402], color="#6B46C1", lw=1.15, ls="--", zorder=4)
    ax.plot([0.630, 0.630], [0.202, 0.602], color="#6B46C1", lw=1.15, ls="--", zorder=4)
    _arrow(ax, 0.630, 0.202, 0.618, 0.202, color="#6B46C1", ls="--", lw=1.15)

    # Column 4: Fixed Open Generator (dashed border)
    _draw_box(
        ax, 0.692, 0.23, 0.114, 0.46,
        "Qwen2.5-VL-3B\n(4-bit, greedy)",
        "Top-3 context\n+ query\n($0 API cost)\n\nModes:\n• Native (txt/img)\n• Image (Severe)",
        facecolor="#FFFBEB", edgecolor="#B7791F", title_color="#744210",
        lw=1.15, ls="--", title_size=7.0, body_size=6.0,
    )

    # Clean arrow Stage 3 container -> Col 4 Generator
    _arrow(ax, 0.646, 0.460, 0.687, 0.460, color="#334E68")
    _pill(ax, 0.667, 0.540, "Top-3\nCtx")

    # Column 5: Evaluation Suite (solid border -> ViScanRAG protocol)
    _draw_box(
        ax, 0.858, 0.10, 0.134, 0.81,
        "Held-Out Test\n(n = 315 VI)",
        "Retrieval:\n• R@1, NDCG@5\n• 95% Bootstrap CI\n• Holm–Bonferroni\n\nEnd-to-End QA:\n• ANLS (τ=0.5, VI)\n• Native vs. Image\n\nDiagnostics:\n• CER, WER, DER\n• NoDiac. & EN Ctrl\n• Latency & VRAM",
        facecolor="#F0FFF4", edgecolor="#2F855A", title_color="#22543D",
        lw=1.35, ls="-", title_size=7.2, body_size=6.0,
    )

    # Clean arrow Col 4 -> Col 5 (generous 0.052 gutter for Ans. pill!)
    _arrow(ax, 0.812, 0.460, 0.853, 0.460, color="#334E68")
    _pill(ax, 0.832, 0.530, "Ans.")

    # Direct Retrieval Evaluation Bypass: straight clean dotted arrow from Stage 3 container -> Stage 5
    _arrow(ax, 0.646, 0.835, 0.853, 0.835, color="#2F855A", ls=":", lw=1.3)
    _pill(ax, 0.750, 0.835, "Top-20 Page Rankings (Direct Eval)", color="#22543D", fc="#F0FFF4", ec="#2F855A", fs=5.8)

    # Clean 4-item bottom legend
    leg_y = 0.032
    ax.plot([0.04, 0.072], [leg_y, leg_y], color="#1B365D", lw=1.35, ls="-")
    ax.text(0.078, leg_y, "ViScanRAG protocol", va="center", ha="left", fontsize=6.5, color="#1B365D")

    ax.plot([0.245, 0.277], [leg_y, leg_y], color="#555555", lw=1.2, ls="--")
    ax.text(0.283, leg_y, "Off-the-shelf models / fusion", va="center", ha="left", fontsize=6.5, color="#444444")

    ax.plot([0.515, 0.547], [leg_y, leg_y], color="#6B46C1", lw=1.2, ls="--")
    ax.text(0.553, leg_y, "P2b + P3 → Fusion", va="center", ha="left", fontsize=6.5, color="#44337A")

    ax.plot([0.720, 0.752], [leg_y, leg_y], color="#2F855A", lw=1.3, ls=":")
    ax.text(0.758, leg_y, "Direct top-20 retrieval eval", va="center", ha="left", fontsize=6.5, color="#22543D")

    fig.tight_layout(pad=0.15)
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / "fig1_architecture.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
        fig.savefig(d / "fig1_architecture.pdf", bbox_inches="tight", pad_inches=0.04)
        print(f"[DONE] Saved {d / 'fig1_architecture'}.{{png,pdf}}")
    plt.close(fig)


def plot_fig5_lncs_case(src_case_png: Path, out_dirs: list[Path]) -> None:
    """Re-layout the GPU-rendered qualitative case (vitextvqa_021) cleanly for LNCS 12.2 cm width."""
    if not src_case_png.exists():
        print(f"[SKIP] Missing {src_case_png}")
        return

    arr = np.asarray(Image.open(src_case_png).convert("RGB"))
    # Detect the two photo panels from the existing 300 DPI GPU render (exact Clean & Severe images)
    # In the 3425x1772 render: left photo sits around x=[25..1005], middle photo around x=[1115..2070], y=[655..1310]
    h, w = arr.shape[:2]

    def _tight_crop_panel(x0_f: float, x1_f: float, y0_f: float, y1_f: float) -> Image.Image:
        sub = arr[int(h * y0_f) : int(h * y1_f), int(w * x0_f) : int(w * x1_f)]
        mask = np.any(sub < 250, axis=2)
        ys = np.where(mask.any(axis=1))[0]
        xs = np.where(mask.any(axis=0))[0]
        if len(ys) and len(xs):
            sub = sub[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1]
        return Image.fromarray(sub)

    clean_crop = _tight_crop_panel(0.005, 0.305, 0.375, 0.78)
    severe_crop = _tight_crop_panel(0.320, 0.615, 0.375, 0.78)

    fig = plt.figure(figsize=(8.2, 2.02), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.32], wspace=0.09)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(clean_crop)
    ax1.set_title("(a) Clean (vitextvqa_13499)", fontsize=8.3, fontweight="bold", pad=3)
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(severe_crop)
    ax2.set_title("(b) Severe (0.40×, blur, noise)", fontsize=8.3, fontweight="bold", pad=3)
    ax2.axis("off")

    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    ax3.axis("off")
    box_text = (
        "Query (vitextvqa_021, Test):\n"
        "\"quán ăn đào duy từ chuyên về món ăn nào ?\"\n"
        "Gold Page: vitextvqa_13499 | Answer: sườn\n\n"
        "P1 PaddleOCR (Clean excerpt):\n"
        "\"SUN DÁO DUY TÚ ban INTGUOI\n"
        " DUR TID 36-85 939.09\"\n"
        "P1 PaddleOCR (Severe excerpt):\n"
        "\"DÀO DUY TU SUÒN\"  [DER = 1.00]\n"
        "Drops: ĐÀO→DÀO, TỪ→TU, SƯỜN→SUÒN\n\n"
        "Severe Top-1 (all 5 miss gold):\n"
        "P1→vitextvqa_1735 | P3→vitextvqa_4664"
    )
    ax3.text(
        0.02,
        0.50,
        box_text,
        va="center",
        ha="left",
        fontsize=6.5,
        family="DejaVu Sans",
        linespacing=1.22,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=0.9),
    )

    fig.subplots_adjust(left=0.01, right=0.99, top=0.89, bottom=0.02, wspace=0.08)
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / "fig5_qualitative_case.pdf", bbox_inches="tight", pad_inches=0.04)
        fig.savefig(d / "fig5_qualitative_case_lncs.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
        print(f"[DONE] Saved {d / 'fig5_qualitative_case.pdf'}")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot LNCS Figure 1 architecture & Figure 5 case study.")
    parser.add_argument("--src-case-png", default="results/figures/fig5_qualitative_case.png")
    args = parser.parse_args()

    out_dirs = [
        Path("paper/taimma2027_submission/figures"),
        Path("paper/taimma2027_submission_vi/figures"),
        Path("results/figures"),
    ]
    plot_fig1_architecture(out_dirs)
    plot_fig5_lncs_case(Path(args.src_case_png), out_dirs)


if __name__ == "__main__":
    main()
