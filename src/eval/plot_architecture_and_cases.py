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
    lw: float = 1.35,
    ls: str = "-",
    title_size: float = 9.2,
    body_size: float = 8.2,
    title_frac: float | None = None,
    body_frac: float | None = None,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=ls,
        zorder=2,
    )
    ax.add_patch(patch)
    if body:
        t_frac = title_frac if title_frac is not None else (0.87 if h > 0.45 else 0.76)
        b_frac = body_frac if body_frac is not None else (0.42 if h > 0.45 else 0.34)
        title_y = y + h * t_frac
        body_y = y + h * b_frac
        ax.text(
            x + w / 2,
            title_y,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            linespacing=1.12,
            zorder=3,
        )
        ax.text(
            x + w / 2,
            body_y,
            body,
            ha="center",
            va="center",
            fontsize=body_size,
            color="#111827",
            linespacing=1.22 if h > 0.45 else 1.18,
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
    color: str = "#1E293B",
    ls: str = "-",
    lw: float = 1.35,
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
            mutation_scale=10.5,
        ),
        zorder=5,
    )


def _edge_label(ax: Any, x: float, y: float, text: str, color: str = "#1E293B", fs: float = 6.8) -> None:
    """Clean borderless label placed above an arrow so it never clips adjacent box borders."""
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
        zorder=6,
    )


def _pill(ax: Any, x: float, y: float, text: str, color: str = "#1E293B", fc: str = "#FFFFFF", ec: str = "#94A3B8", fs: float = 7.2) -> None:
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight="bold",
        color=color,
        linespacing=1.05,
        bbox=dict(boxstyle="round,pad=0.14", facecolor=fc, edgecolor=ec, linewidth=0.75),
        zorder=6,
    )


def plot_fig1_architecture(out_dirs: list[Path]) -> None:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    fig, ax = plt.subplots(figsize=(9.5, 4.55), dpi=300)
    ax.set_xlim(-0.012, 1.012)
    ax.set_ylim(-0.010, 1.005)
    ax.axis("off")

    # Stage header badges along top
    headers = [
        (0.088, "1. Benchmark Corpus", "#1A365D"),
        (0.283, "2. Degradation", "#334E68"),
        (0.522, "3. Retrieval & Fusion", "#334E68"),
        (0.746, "4. Generator", "#744210"),
        (0.928, "5. Test Eval", "#22543D"),
    ]
    for hx, htxt, hcol in headers:
        ax.text(hx, 0.962, htxt, ha="center", va="center", fontsize=10.0, fontweight="bold", color=hcol)

    # Subtle shaded container for Stage 2 and Stage 3
    for gx, gy, gw, gh, gfc, gec in [
        (0.220, 0.095, 0.126, 0.825, "#F8FAFC", "#94A3B8"),
        (0.412, 0.095, 0.220, 0.825, "#F8FAFC", "#94A3B8"),
    ]:
        ax.add_patch(
            FancyBboxPatch(
                (gx, gy), gw, gh,
                boxstyle="round,pad=0.006,rounding_size=0.014",
                facecolor=gfc, edgecolor=gec, linewidth=0.9, linestyle=":", zorder=1,
            )
        )

    # Column 1: Benchmark Corpus (solid border -> ViScanRAG protocol)
    _draw_box(
        ax, 0.005, 0.095, 0.165, 0.825,
        "Official Test Splits\n(seed = 42)",
        "• ViOCRVQA† (VI)\n  300 imgs / 150 QA\n• ViInfoVQA (VI)\n  192 imgs / 150 QA\n• ViTextVQA (VI)\n  300 imgs / 150 QA\n• ViDoRe Info (EN)\n  300 imgs / 150 QA\n\n1,092 imgs | 600 QA\n180 Dev / 420 Test\nPer-dataset pools",
        facecolor="#EBF4FF", edgecolor="#2B6CB0", title_color="#1A365D",
        lw=1.5, ls="-", title_size=9.0, body_size=7.9, title_frac=0.90, body_frac=0.43,
    )

    # Column 2: Capture Degradation (solid borders -> ViScanRAG protocol)
    _draw_box(
        ax, 0.227, 0.675, 0.112, 0.225,
        "Clean (1.00×)", "Original test\nimages",
        facecolor="#E6FFFA", edgecolor="#2C7A7B", title_color="#234E52",
        lw=1.4, ls="-", title_size=8.5, body_size=7.9, title_frac=0.73, body_frac=0.31,
    )
    _draw_box(
        ax, 0.227, 0.395, 0.112, 0.225,
        "Mild (0.675×)", "Scale 0.675×,\n±3°, JPEG 60",
        facecolor="#FEFCBF", edgecolor="#B7791F", title_color="#744210",
        lw=1.4, ls="-", title_size=8.5, body_size=7.9, title_frac=0.73, body_frac=0.31,
    )
    _draw_box(
        ax, 0.227, 0.115, 0.112, 0.225,
        "Severe (0.40×)", "Blur 3×3, ±7°,\nshadow, Q=35",
        facecolor="#FED7D7", edgecolor="#C53030", title_color="#742A2A",
        lw=1.4, ls="-", title_size=8.5, body_size=7.9, title_frac=0.73, body_frac=0.31,
    )

    # Clean single arrow Col 1 -> Col 2 container
    _arrow(ax, 0.176, 0.508, 0.214, 0.508, color="#1E293B")
    _edge_label(ax, 0.195, 0.548, "Pages", fs=6.5)

    # Column 3: Retrieval & Fusion (dashed borders; w=0.178 to keep wide purple arrow lane)
    _draw_box(
        ax, 0.419, 0.735, 0.178, 0.170,
        "Legacy OCR: P1 & P2a",
        "P1 PaddleOCR → BGE-M3/B0\nP2a Docling → BGE-M3",
        facecolor="#FFF5F0", edgecolor="#D55E00", title_color="#9C4221",
        lw=1.35, ls="--", title_size=8.2, body_size=7.5, title_frac=0.76, body_frac=0.32,
    )
    _draw_box(
        ax, 0.419, 0.530, 0.178, 0.170,
        "VLM-OCR: P2b",
        "Qwen2.5-VL (4-bit, 768px)\n→ BGE-M3, B0 & NoDiac.",
        facecolor="#FFFBEB", edgecolor="#D69E2E", title_color="#744210",
        lw=1.35, ls="--", title_size=8.2, body_size=7.5, title_frac=0.76, body_frac=0.32,
    )
    _draw_box(
        ax, 0.419, 0.325, 0.178, 0.170,
        "OCR-Free Visual: P3",
        "ColQwen2.5-v0.2 (4-bit NF4)\n→ Multi-Vector MaxSim",
        facecolor="#E6FFFA", edgecolor="#009E73", title_color="#22543D",
        lw=1.35, ls="--", title_size=8.2, body_size=7.5, title_frac=0.76, body_frac=0.32,
    )
    _draw_box(
        ax, 0.419, 0.115, 0.178, 0.175,
        "Fusion (P2b + P3)",
        "Score: F-MM, F-Z (CombSUM)\nRank: RRF-Fix/Ora/Adp",
        facecolor="#F3E8FF", edgecolor="#6B46C1", title_color="#44337A",
        lw=1.35, ls="--", title_size=8.2, body_size=7.5, title_frac=0.76, body_frac=0.32,
    )

    # Clean single arrow Col 2 container -> Col 3 container (full words, no abbreviations)
    _arrow(ax, 0.352, 0.508, 0.406, 0.508, color="#1E293B")
    _edge_label(ax, 0.379, 0.560, "Degraded\nImages", fs=6.0)

    # Clear, bold Purple Dashed Bracket inside Stage 3 right lane (x=0.602..0.623)
    p_col = "#5B21B6"
    ax.plot([0.602, 0.623], [0.615, 0.615], color=p_col, lw=1.85, ls="--", zorder=4)
    ax.plot([0.602, 0.623], [0.410, 0.410], color=p_col, lw=1.85, ls="--", zorder=4)
    ax.plot([0.623, 0.623], [0.202, 0.615], color=p_col, lw=1.85, ls="--", zorder=4)
    ax.scatter([0.603, 0.603], [0.615, 0.410], color=p_col, s=16, zorder=6)
    ax.annotate(
        "",
        xy=(0.601, 0.202),
        xytext=(0.624, 0.202),
        arrowprops=dict(
            arrowstyle="-|>",
            color=p_col,
            lw=1.85,
            linestyle="-",
            shrinkA=0,
            shrinkB=0,
            mutation_scale=12.5,
        ),
        zorder=6,
    )

    # Column 4: Fixed Open Generator (dashed border)
    _draw_box(
        ax, 0.694, 0.175, 0.106, 0.555,
        "Qwen2.5-VL\n(3B, 4-bit)",
        "Top-3 context\n+ query\n(greedy, $0)\n\nModes:\n• Native\n  (text / image)\n• Image\n  (Severe)",
        facecolor="#FFFBEB", edgecolor="#B7791F", title_color="#744210",
        lw=1.35, ls="--", title_size=8.4, body_size=7.6, title_frac=0.87, body_frac=0.39,
    )

    # Clean arrow Stage 3 container -> Col 4 Generator (full words: Top-3 Contexts)
    _arrow(ax, 0.638, 0.452, 0.688, 0.452, color="#1E293B")
    _edge_label(ax, 0.663, 0.506, "Top-3\nContexts", fs=6.0)

    # Column 5: Evaluation Suite (solid border -> ViScanRAG protocol)
    _draw_box(
        ax, 0.862, 0.095, 0.132, 0.825,
        "Held-Out Test\n(n = 315 VI)",
        "Retrieval:\n• R@1, NDCG@5\n• 95% Boot. CI\n• Holm-Bonf.\n\nEnd-to-End QA:\n• ANLS (τ=0.5)\n• Native vs. Img\n\nDiagnostics:\n• CER/WER/DER\n• NoDiac., EN\n• Latency/VRAM",
        facecolor="#F0FFF4", edgecolor="#2F855A", title_color="#22543D",
        lw=1.5, ls="-", title_size=8.6, body_size=7.6, title_frac=0.90, body_frac=0.42,
    )

    # Clean arrow Col 4 -> Col 5 (full word: Answers)
    _arrow(ax, 0.806, 0.452, 0.856, 0.452, color="#1E293B")
    _edge_label(ax, 0.831, 0.492, "Answers", fs=6.0)

    # Direct Retrieval Evaluation Bypass: straight clean dotted arrow from Stage 3 container -> Stage 5
    _arrow(ax, 0.638, 0.840, 0.856, 0.840, color="#2F855A", ls=":", lw=1.6)
    _pill(ax, 0.747, 0.840, "Top-20 Rankings (Direct)", color="#22543D", fc="#F0FFF4", ec="#2F855A", fs=7.4)

    # Clean 4-item bottom legend
    leg_y = 0.032
    ax.plot([0.025, 0.058], [leg_y, leg_y], color="#1B365D", lw=1.6, ls="-")
    ax.text(0.064, leg_y, "ViScanRAG protocol", va="center", ha="left", fontsize=8.4, fontweight="bold", color="#1B365D")

    ax.plot([0.265, 0.298], [leg_y, leg_y], color="#475569", lw=1.5, ls="--")
    ax.text(0.304, leg_y, "Off-the-shelf / fusion", va="center", ha="left", fontsize=8.4, fontweight="bold", color="#334155")

    ax.plot([0.525, 0.558], [leg_y, leg_y], color="#6B46C1", lw=1.5, ls="--")
    ax.text(0.564, leg_y, "P2b + P3 → Fusion", va="center", ha="left", fontsize=8.4, fontweight="bold", color="#44337A")

    ax.plot([0.745, 0.778], [leg_y, leg_y], color="#2F855A", lw=1.6, ls=":")
    ax.text(0.784, leg_y, "Direct top-20 eval", va="center", ha="left", fontsize=8.4, fontweight="bold", color="#22543D")

    fig.tight_layout(pad=0.10)
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / "fig1_architecture.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
        fig.savefig(d / "fig1_architecture.pdf", bbox_inches="tight", pad_inches=0.06)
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

    fig = plt.figure(figsize=(7.7, 1.86), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[0.90, 0.90, 1.55], wspace=0.06)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(clean_crop)
    ax1.set_title("(a) Clean (vitextvqa_13499)", fontsize=8.4, fontweight="bold", pad=3)
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(severe_crop)
    ax2.set_title("(b) Severe (0.40×, blur, noise)", fontsize=8.4, fontweight="bold", pad=3)
    ax2.axis("off")

    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    ax3.axis("off")
    box_text = (
        "Query (vitextvqa_021, Test):\n"
        "\"quán ăn đào duy từ chuyên về món ăn nào ?\"\n"
        "Gold: vitextvqa_13499 | Answer: sườn\n\n"
        "P1 PaddleOCR (Clean excerpt):\n"
        "\"SUN DÁO DUY TÚ ban INTGUOI\n"
        " DUR TID 36-85 939.09\"\n"
        "P1 PaddleOCR (Severe, DER = 1.00):\n"
        "\"DÀO DUY TU SUÒN\"\n"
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
        fontsize=7.3,
        family="DejaVu Sans",
        linespacing=1.18,
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=0.9),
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
