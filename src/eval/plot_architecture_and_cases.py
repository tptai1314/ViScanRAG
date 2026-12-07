"""Generate Figure 1 (ViScanRAG System Architecture) and Figure 5 (Qualitative Case Study).

- Figure 1 (`paper/figures/fig1_architecture.{pdf,png}`):
    Clean vector architecture diagram illustrating the 4 published benchmarks,
    3-level controlled scan degradation, 4 retrieval pipelines (P1-P4 + Adaptive RRF),
    fixed Gemini 2.5 Flash generator, and evaluation suite.
- Figure 5 (`results/figures/fig5_qualitative_case.{pdf,png}`):
    Auto-generated qualitative diagnostic panel from `results/error_cases_30.csv`
    comparing Clean vs. Severe page images alongside P1 OCR diacritic collapse (DER)
    and retrieval outcomes across P1, P3, and P4.

Usage:
    python -m src.eval.plot_architecture_and_cases --config configs/experiment.yaml --arch-only
    python -m src.eval.plot_architecture_and_cases --config configs/experiment.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import textwrap
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

from src.pipelines.common import load_config, load_corpus, load_qa, resolve_image_path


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
    lw: float = 1.4,
    title_size: float = 9.0,
    body_size: float = 7.6,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=2,
    )
    ax.add_patch(patch)
    if body:
        title_y = y + h * (0.85 if h > 0.5 else 0.72)
        body_y = y + h * (0.42 if h > 0.5 else 0.34)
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
            linespacing=1.32 if h > 0.5 else 1.25,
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


def _arrow(ax: Any, x1: float, y1: float, x2: float, y2: float, color: str = "#334E68") -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.35, shrinkA=2, shrinkB=2),
        zorder=4,
    )


def plot_fig1_architecture(out_dirs: list[Path]) -> None:
    fig, ax = plt.subplots(figsize=(13.2, 5.6), dpi=300)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Title banner
    ax.text(
        0.50,
        0.96,
        "ViScanRAG: Controlled Benchmark & Multimodal RAG Architecture (P1–P4)",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#102A43",
    )

    # Column 1: Published Benchmarks
    _draw_box(
        ax,
        0.015,
        0.16,
        0.175,
        0.72,
        "4 Published Datasets\n(seed=42)",
        "• ViOCRVQA (VI)\n  150 imgs / 60 QA\n• ViInfographicVQA (VI)\n  150 imgs / 60 QA\n• ViTextVQA (VI)\n  150 imgs / 60 QA\n• ViDoRe DocVQA (EN)\n  100 imgs / 100 QA\n\nTotal: 550 imgs / 280 QA",
        facecolor="#EBF4FF",
        edgecolor="#2B6CB0",
        title_color="#1A365D",
        title_size=8.8,
        body_size=7.3,
    )

    # Column 2: Controlled Scan Degradation
    _draw_box(
        ax,
        0.225,
        0.65,
        0.155,
        0.21,
        "Clean (200 DPI)",
        "Original test images\nstandardized canvas",
        facecolor="#E6FFFA",
        edgecolor="#2C7A7B",
        title_color="#234E52",
    )
    _draw_box(
        ax,
        0.225,
        0.41,
        0.155,
        0.21,
        "Mild (Office Scan)",
        "135 DPI, skew ±3°,\nJPEG Q=60",
        facecolor="#FEFCBF",
        edgecolor="#B7791F",
        title_color="#744210",
    )
    _draw_box(
        ax,
        0.225,
        0.17,
        0.155,
        0.21,
        "Severe (Aged/Phone)",
        "80 DPI, blur, skew ±7°,\nnoise + shadow, Q=35",
        facecolor="#FED7D7",
        edgecolor="#C53030",
        title_color="#742A2A",
    )
    ax.text(
        0.302,
        0.89,
        "Scan Degradation",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color="#334E68",
    )

    # Arrows Col 1 -> Col 2
    for cy in (0.755, 0.515, 0.275):
        _arrow(ax, 0.192, cy, 0.223, cy)

    # Column 3: 3 Single Retrieval Pipelines + P4 Fusion
    _draw_box(
        ax,
        0.428,
        0.69,
        0.195,
        0.165,
        "P1: Traditional OCR",
        "PaddleOCR (vi/en) → Chunks\n→ BGE-M3 + Max-Pooling",
        facecolor="#FFF5F0",
        edgecolor="#D55E00",
        title_color="#9C4221",
    )
    _draw_box(
        ax,
        0.428,
        0.485,
        0.195,
        0.165,
        "P2: Layout-Aware OCR",
        "Docling (Img → Markdown)\n→ BGE-M3 + Max-Pooling",
        facecolor="#EBF8FF",
        edgecolor="#0072B2",
        title_color="#1A365D",
    )
    _draw_box(
        ax,
        0.428,
        0.28,
        0.195,
        0.165,
        "P3: OCR-Free Visual",
        "ColQwen2 (4-bit NF4, T4)\n→ Patch Multi-Vector MaxSim",
        facecolor="#E6FFFA",
        edgecolor="#009E73",
        title_color="#22543D",
    )
    _draw_box(
        ax,
        0.428,
        0.075,
        0.195,
        0.165,
        "P4: Hybrid RRF (Ours)",
        "Weighted & Quality-Aware RRF\nFuse P2 + P3 (k=60, w∈[0.15,0.55])",
        facecolor="#F3E8FF",
        edgecolor="#4B0082",
        title_color="#44337A",
        lw=1.8,
    )
    ax.text(
        0.525,
        0.892,
        "Image-Level Retrieval (P1–P4)",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color="#334E68",
    )

    # Arrows Col 2 -> Col 3 (via vertical bus at x=0.402)
    ax.plot([0.402, 0.402], [0.275, 0.772], color="#334E68", lw=1.3, zorder=3)
    for cy in (0.755, 0.515, 0.275):
        ax.plot([0.388, 0.402], [cy, cy], color="#334E68", lw=1.3, zorder=3)
    for ty in (0.772, 0.568, 0.362):
        _arrow(ax, 0.402, ty, 0.422, ty)

    # Feed P2 & P3 into P4 cleanly via dashed purple bracket on the left-bottom gap
    ax.plot([0.640, 0.640], [0.158, 0.548], color="#4B0082", lw=1.25, ls="--", zorder=3)
    ax.plot([0.629, 0.640], [0.548, 0.548], color="#4B0082", lw=1.25, ls="--", zorder=3)
    ax.plot([0.629, 0.640], [0.342, 0.342], color="#4B0082", lw=1.25, ls="--", zorder=3)
    _arrow(ax, 0.640, 0.158, 0.629, 0.158, color="#4B0082")

    # Column 4: Fixed Generator
    _draw_box(
        ax,
        0.680,
        0.34,
        0.140,
        0.34,
        "Fixed Generator",
        "Gemini 2.5 Flash\n(temp = 0.0)\n\nInput:\nTop-3 Retrieved\nPages + Query",
        facecolor="#FFFBEB",
        edgecolor="#D69E2E",
        title_color="#744210",
    )

    # Bus from P1-P4 -> Generator
    ax.plot([0.658, 0.658], [0.178, 0.772], color="#334E68", lw=1.3, zorder=3)
    for ty in (0.772, 0.585, 0.380, 0.178):
        ax.plot([0.629, 0.658], [ty, ty], color="#334E68", lw=1.2, zorder=3)
    _arrow(ax, 0.658, 0.51, 0.674, 0.51)

    # Column 5: Evaluation Suite
    _draw_box(
        ax,
        0.848,
        0.16,
        0.140,
        0.72,
        "Evaluation\nSuite",
        "Retrieval:\n• Recall@1, @5\n• NDCG@5\n\nEnd-to-End QA:\n• ANLS\n• LLM-Judge (1–5)\n\nVietnamese:\n• DER (Diacritics)\n• EN vs. VI Slope\n• Latency / VRAM",
        facecolor="#F0FFF4",
        edgecolor="#2F855A",
        title_color="#22543D",
        title_size=8.6,
        body_size=7.2,
    )
    _arrow(ax, 0.826, 0.51, 0.842, 0.51)
    # Direct retrieval evaluation arrow bypassing generator
    ax.plot([0.658, 0.658, 0.835, 0.835], [0.772, 0.855, 0.855, 0.75], color="#2F855A", lw=1.15, ls=":", zorder=3)
    _arrow(ax, 0.835, 0.75, 0.842, 0.75, color="#2F855A")
    ax.text(0.748, 0.875, "Page-level Rankings", ha="center", va="center", fontsize=7.5, color="#2F855A")

    fig.tight_layout(pad=0.3)
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / "fig1_architecture.png", dpi=300, bbox_inches="tight")
        fig.savefig(d / "fig1_architecture.pdf", bbox_inches="tight")
        print(f"[DONE] Saved {d / 'fig1_architecture'}.{{png,pdf}}")
    plt.close(fig)


def plot_fig5_qualitative_case(
    cfg: dict[str, Any], out_dir: Path, target_qid: str | None = None
) -> None:
    results_dir = Path(cfg["paths"]["results_dir"])
    cache_dir = Path(cfg["paths"]["cache_dir"])
    pages_dir = Path(cfg["paths"]["pages_dir"])
    err_csv = results_dir / "error_cases_30.csv"
    if not err_csv.exists():
        print("[SKIP] fig5: missing results/error_cases_30.csv")
        return

    with open(err_csv, "r", encoding="utf-8") as f:
        err_rows = list(csv.DictReader(f))
    if not err_rows:
        return

    chosen = None
    if target_qid:
        chosen = next((r for r in err_rows if r["qid"] == target_qid), None)
    if chosen is None:
        # Prefer an OCR diacritic/blur collapse case where P3/P4 succeeded
        chosen = next(
            (r for r in err_rows if r["draft_error_category"] == "ocr_diacritic_or_blur_collapse"),
            err_rows[0],
        )

    corpus_by_id = {r["image_id"]: r for r in load_corpus(cfg["paths"]["corpus_file"])}
    qa_by_qid = {q["qid"]: q for q in load_qa(cfg["paths"]["qa_file"])}
    qid = chosen["qid"]
    gold_id = chosen["gold_image"]
    if gold_id not in corpus_by_id or qid not in qa_by_qid:
        return

    clean_path = resolve_image_path(corpus_by_id[gold_id], pages_dir, "clean")
    severe_path = resolve_image_path(corpus_by_id[gold_id], pages_dir, "severe")

    def _read_ocr(lvl: str) -> str:
        p = cache_dir / "ocr_p1" / lvl / f"{gold_id}.json"
        if not p.exists():
            return "(OCR cache unavailable)"
        return json.loads(p.read_text(encoding="utf-8")).get("text", "")[:260].replace("\n", " ")

    fig = plt.figure(figsize=(11.5, 5.2), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.25], wspace=0.14)

    ax1 = fig.add_subplot(gs[0, 0])
    if clean_path.exists():
        ax1.imshow(Image.open(clean_path).convert("RGB"))
    ax1.set_title(f"Clean Image ({gold_id})", fontsize=9.8, fontweight="bold")
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[0, 1])
    if severe_path.exists():
        ax2.imshow(Image.open(severe_path).convert("RGB"))
    ax2.set_title("Severe Scan Degradation", fontsize=9.8, fontweight="bold")
    ax2.axis("off")

    ax3 = fig.add_subplot(gs[0, 2])
    ax3.axis("off")
    qa = qa_by_qid[qid]
    summary_text = (
        f"Query ({qa['source_dataset']}):\n"
        + textwrap.fill(qa["question"], 44)
        + f"\n\nGround Truth:\n  {qa['answer']}\n\n"
        + f"P1 Severe DER: {chosen.get('p1_severe_der', 'N/A')}\n"
        + f"Top-1 Hit (Severe): P1={chosen['p1_r1']} | P2={chosen['p2_r1']} | "
        + f"P3={chosen['p3_r1']} | P4={chosen['p4_r1']}\n\n"
        + "P1 OCR (Clean excerpt):\n"
        + textwrap.fill(_read_ocr("clean"), 44)
        + "\n\nP1 OCR (Severe excerpt):\n"
        + textwrap.fill(_read_ocr("severe"), 44)
    )
    ax3.text(
        0.02,
        0.98,
        summary_text,
        va="top",
        ha="left",
        fontsize=8.1,
        family="DejaVu Sans",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )

    fig.suptitle(
        f"Qualitative Diagnostic Case ({qid} — {chosen['draft_error_category']})",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig5_qualitative_case.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "fig5_qualitative_case.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[DONE] Saved {out_dir / 'fig5_qualitative_case'}.{{png,pdf}}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Figure 1 architecture & Figure 5 case study.")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--arch-only", action="store_true")
    parser.add_argument("--qid", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    res_fig_dir = Path(cfg["paths"]["results_dir"]) / "figures"
    plot_fig1_architecture([res_fig_dir, Path("paper/figures")])
    if not args.arch_only:
        plot_fig5_qualitative_case(cfg, res_fig_dir, target_qid=args.qid)


if __name__ == "__main__":
    main()
