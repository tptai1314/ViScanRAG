"""Generate publication-ready figures (300 DPI PNG + PDF vector) for ViScanRAG paper.

Generates from `results/*.csv`:
  - fig2_degradation_curves.{pdf,png}:
      (a) Vietnamese NDCG@5 across Clean -> Mild -> Severe for P1-P4
      (b) Relative degradation drop (%) Clean -> Severe: Vietnamese vs. English Control
  - fig3_domain_and_ablation.{pdf,png}:
      (a) Per-domain NDCG@5 (ViOCRVQA, ViInfographicVQA, ViTextVQA) at Clean vs. Severe
      (b) Weighted RRF ablation curve over w in [0.2, 0.7] for P2+P3 vs. P1+P3
  - fig4_der_and_tradeoff.{pdf,png}:
      (a) Vietnamese Diacritic Error Rate (DER) under Mild & Severe by domain (P1 vs. P2)
      (b) Accuracy (VI Severe NDCG@5) vs. Retrieval Latency trade-off across P1-P4

Usage:
    python -m src.eval.plot_paper_figures --results-dir results --out-dir results/figures
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Publication styling (colorblind-safe Okabe-Ito inspired palette)
PIPELINE_STYLE = {
    "p1": {"label": "P1: PaddleOCR + BGE-M3", "color": "#D55E00", "marker": "o", "ls": "--"},
    "p2": {"label": "P2: Docling + BGE-M3", "color": "#0072B2", "marker": "s", "ls": "-."},
    "p3": {"label": "P3: ColQwen2 (4-bit)", "color": "#009E73", "marker": "^", "ls": ":"},
    "p4": {"label": "P4: Hybrid RRF (Ours)", "color": "#4B0082", "marker": "D", "ls": "-"},
}

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.8,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _save_both(fig: Any, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[DONE] Saved {out_dir / stem}.{{png,pdf}}")


def plot_fig2_degradation(results_dir: Path, out_dir: Path) -> None:
    ret_rows = _read_csv(results_dir / "retrieval_summary.csv")
    slope_rows = _read_csv(results_dir / "en_vs_vi_slope.csv")
    if not ret_rows:
        print("[SKIP] fig2: missing retrieval_summary.csv")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=300)

    # Panel (a): VI Clean -> Mild -> Severe curve
    levels = ["clean", "mild", "severe"]
    x_pos = np.arange(len(levels))
    by_pipe: dict[str, dict[str, float]] = defaultdict(dict)
    for r in ret_rows:
        by_pipe[r["pipeline"]][r["level"]] = float(r["vi_ndcg@5"])

    for p in ("p1", "p2", "p3", "p4"):
        if p not in by_pipe:
            continue
        ys = [by_pipe[p].get(l, np.nan) for l in levels]
        st = PIPELINE_STYLE[p]
        ax1.plot(
            x_pos,
            ys,
            label=st["label"],
            color=st["color"],
            marker=st["marker"],
            linestyle=st["ls"],
            linewidth=2.2 if p == "p4" else 1.8,
            markersize=6.5,
        )
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(["Clean\n(200 DPI)", "Mild\n(135 DPI, ±3°)", "Severe\n(80 DPI, Blur+Noise)"])
    ax1.set_ylabel("Vietnamese NDCG@5")
    ax1.set_ylim(0.0, 1.05)
    ax1.set_title("(a) Vietnamese Retrieval Robustness Across Scan Noise", fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.9)

    # Panel (b): Relative drop (%) EN vs VI (Clean -> Severe)
    if slope_rows:
        pipes = [r["pipeline"] for r in slope_rows if r["pipeline"] in PIPELINE_STYLE]
        vi_drops = [float(r["vi_rel_drop_pct"]) for r in slope_rows if r["pipeline"] in PIPELINE_STYLE]
        en_drops = [float(r["en_rel_drop_pct"]) for r in slope_rows if r["pipeline"] in PIPELINE_STYLE]
        bx = np.arange(len(pipes))
        w = 0.34
        b1 = ax2.bar(bx - w / 2, vi_drops, width=w, label="Vietnamese (3 benchmarks)", color="#C0392B", alpha=0.88)
        b2 = ax2.bar(bx + w / 2, en_drops, width=w, label="English Control (ViDoRe)", color="#2980B9", alpha=0.88)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax2.annotate(
                    f"{h:.1f}%",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.2,
                )
        ax2.set_xticks(bx)
        ax2.set_xticklabels([p.upper() for p in pipes])
        ax2.set_ylabel("Relative NDCG@5 Drop (%, Clean → Severe)")
        ax2.set_title("(b) Language Sensitivity: VI vs. EN Degradation Drop", fontweight="bold")
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        ax2.legend(loc="upper right", frameon=True, framealpha=0.9)
    else:
        ax2.text(0.5, 0.5, "Run analyze_results.py for EN vs VI slopes", ha="center", va="center")

    fig.tight_layout()
    _save_both(fig, out_dir, "fig2_degradation_curves")


def plot_fig3_domain_and_ablation(results_dir: Path, out_dir: Path) -> None:
    dom_rows = _read_csv(results_dir / "ablation_by_domain.csv")
    abl_rows = _read_csv(results_dir / "rrf_ablation.csv")
    if not dom_rows and not abl_rows:
        print("[SKIP] fig3: missing domain/ablation CSVs")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=300)

    # Panel (a): Severe NDCG@5 per Vietnamese domain
    if dom_rows:
        domains = [
            ("viocrvqa", "ViOCRVQA\n(Typography)"),
            ("viinfographicvqa", "ViInfographicVQA\n(Charts/Layout)"),
            ("vitextvqa", "ViTextVQA\n(Scene Text)"),
        ]
        lookup: dict[tuple[str, str, str], float] = {}
        for r in dom_rows:
            lookup[(r["pipeline"], r["level"], r["dataset"])] = float(r["ndcg@5"])

        x = np.arange(len(domains))
        pipes = ["p1", "p2", "p3", "p4"]
        w = 0.19
        for i, p in enumerate(pipes):
            vals = [lookup.get((p, "severe", d_key), 0.0) for d_key, _ in domains]
            st = PIPELINE_STYLE[p]
            ax1.bar(
                x + (i - 1.5) * w,
                vals,
                width=w,
                label=st["label"],
                color=st["color"],
                alpha=0.9,
            )
        ax1.set_xticks(x)
        ax1.set_xticklabels([lbl for _, lbl in domains])
        ax1.set_ylabel("NDCG@5 under Severe Scan Noise")
        ax1.set_ylim(0.0, 1.05)
        ax1.set_title("(a) Domain-Specific Performance (Severe Level)", fontweight="bold")
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        ax1.legend(loc="upper right", fontsize=8.0, frameon=True)

    # Panel (b): RRF weight ablation
    if abl_rows:
        by_series: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
        for r in abl_rows:
            by_series[(r["pair"], r["level"])].append(
                (float(r["weight_ocr"]), float(r["vi_ndcg@5"]))
            )
        style_map = {
            ("p2+p3", "clean"): ("P2+P3 (Clean)", "#1B4F72", "-", "o"),
            ("p2+p3", "mild"): ("P2+P3 (Mild)", "#2E86C1", "--", "s"),
            ("p2+p3", "severe"): ("P2+P3 (Severe)", "#6C3483", "-", "D"),
            ("p1+p3", "severe"): ("P1+P3 (Severe)", "#CA6F1E", ":", "^"),
        }
        for key, (lbl, col, ls, mk) in style_map.items():
            pts = sorted(by_series.get(key, []))
            if not pts:
                continue
            ws, ys = zip(*pts)
            ax2.plot(ws, ys, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=6)
        ax2.set_xlabel("OCR Branch Weight $w$ in Weighted RRF")
        ax2.set_ylabel("Vietnamese NDCG@5")
        ax2.set_ylim(0.0, 1.05)
        ax2.set_title("(b) Weighted RRF Fusion Ablation ($k=60$)", fontweight="bold")
        ax2.grid(True, linestyle="--", alpha=0.35)
        ax2.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    _save_both(fig, out_dir, "fig3_domain_and_ablation")


def plot_fig4_der_and_tradeoff(results_dir: Path, out_dir: Path) -> None:
    der_p1 = _read_csv(results_dir / "der_p1_summary.csv")
    der_p2 = _read_csv(results_dir / "der_p2_summary.csv")
    sys_rows = _read_csv(results_dir / "system_cost_latency.csv")
    ret_rows = _read_csv(results_dir / "retrieval_summary.csv")
    if not der_p1 and not sys_rows:
        print("[SKIP] fig4: missing DER and system cost CSVs")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=300)

    # Panel (a): Vietnamese DER (P1 vs P2 on Mild & Severe)
    if der_p1 or der_p2:
        scopes = ["viocrvqa", "viinfographicvqa", "vitextvqa", "all_vi"]
        scope_labels = ["ViOCRVQA", "ViInfoVQA", "ViTextVQA", "All VI"]
        d_map: dict[tuple[str, str, str], float] = {}
        for r in der_p1 + der_p2:
            d_map[(r["pipeline"], r["level"], r["scope"])] = float(r["mean_der"]) * 100.0

        x = np.arange(len(scopes))
        w = 0.2
        series = [
            ("p1_paddleocr", "mild", "P1 Mild", "#F39C12"),
            ("p1_paddleocr", "severe", "P1 Severe", "#C0392B"),
            ("p2_docling", "mild", "P2 Mild", "#5DADE2"),
            ("p2_docling", "severe", "P2 Severe", "#1F618D"),
        ]
        for idx, (pl, lv, lbl, col) in enumerate(series):
            vals = [d_map.get((pl, lv, s), 0.0) for s in scopes]
            if any(v > 0 for v in vals):
                ax1.bar(x + (idx - 1.5) * w, vals, width=w, label=lbl, color=col, alpha=0.9)
        ax1.set_xticks(x)
        ax1.set_xticklabels(scope_labels)
        ax1.set_ylabel("Diacritic Error Rate — DER (%)")
        ax1.set_title("(a) Vietnamese OCR Diacritic Loss Under Degradation", fontweight="bold")
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        ax1.legend(loc="upper left", frameon=True)

    # Panel (b): Accuracy vs Latency trade-off
    if sys_rows and ret_rows:
        sev_ndcg = {
            r["pipeline"]: float(r["vi_ndcg@5"])
            for r in ret_rows
            if r["level"] == "severe"
        }
        for r in sys_rows:
            p = r["pipeline"]
            if p not in sev_ndcg or p not in PIPELINE_STYLE:
                continue
            lat = float(r["retrieval_latency_ms"])
            acc = sev_ndcg[p]
            idx_s = float(r["indexing_sec_per_image"])
            st = PIPELINE_STYLE[p]
            ax2.scatter(
                lat,
                acc,
                s=max(80, idx_s * 120),
                color=st["color"],
                marker=st["marker"],
                label=f"{st['label']} ({idx_s:.2f}s/img)",
                edgecolors="black",
                linewidths=0.7,
                zorder=4,
            )
            ax2.annotate(
                p.upper(),
                xy=(lat, acc),
                xytext=(6, 4),
                textcoords="offset points",
                fontweight="bold",
                fontsize=9,
            )
        ax2.set_xlabel("Mean Query Retrieval Latency (ms / query)")
        ax2.set_ylabel("Vietnamese Severe NDCG@5")
        ax2.set_ylim(0.0, 1.05)
        ax2.set_title("(b) Accuracy–Latency Trade-Off (Bubble Size = Indexing s/img)", fontweight="bold")
        ax2.grid(True, linestyle="--", alpha=0.35)
        ax2.legend(loc="lower right", fontsize=8.0, frameon=True)

    fig.tight_layout()
    _save_both(fig, out_dir, "fig4_der_and_tradeoff")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot ViScanRAG paper figures.")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out-dir", default="results/figures")
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    plot_fig2_degradation(res_dir, out_dir)
    plot_fig3_domain_and_ablation(res_dir, out_dir)
    plot_fig4_der_and_tradeoff(res_dir, out_dir)


if __name__ == "__main__":
    main()
