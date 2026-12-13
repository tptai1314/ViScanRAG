"""Generate new publication-grade figures (Figs 6, 7, 8) for the complete ViScanRAG paper.

Outputs (PDF vector + 300 DPI PNG) to `paper/viscanrag_complete/figures` and `results/figures`:
  - fig6_semisup_framework.{pdf,png}: Semi-Supervised Degradation-Invariant QLoRA architecture
  - fig7_semisup_ablation_scaling.{pdf,png}: Ablation across Clean/Mild/Severe + Unlabeled Scaling & EN Zero-Forgetting
  - fig8_semisup_domain_and_recovery.{pdf,png}: Per-domain Severe retrieval gains + real qualitative recovery images
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.2,
        "axes.labelsize": 8.3,
        "legend.fontsize": 6.8,
        "xtick.labelsize": 7.7,
        "ytick.labelsize": 7.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _save_both(fig: Any, out_dirs: list[Path], stem: str) -> None:
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
        fig.savefig(d / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.08)
        print(f"[DONE] Saved {d / stem}.{{png,pdf}}")
    plt.close(fig)


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _box(
    ax: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    fc: str,
    ec: str,
    tc: str,
    ls: str = "-",
    lw: float = 1.4,
    ts: float = 8.2,
    bs: float = 7.0,
    t_frac: float = 0.79,
    b_frac: float = 0.35,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h * t_frac,
        title,
        ha="center",
        va="center",
        fontsize=ts,
        fontweight="bold",
        color=tc,
        linespacing=1.12,
        zorder=3,
    )
    if body:
        ax.text(
            x + w / 2,
            y + h * b_frac,
            body,
            ha="center",
            va="center",
            fontsize=bs,
            color="#111827",
            linespacing=1.22,
            zorder=3,
        )


def _arrow(
    ax: Any,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#334155",
    ls: str = "-",
    label: str = "",
    lx: float | None = None,
    ly: float | None = None,
) -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.30,head_length=0.42", color=color, lw=1.35, ls=ls),
        zorder=4,
    )
    if label:
        tx = (x1 + x2) / 2 if lx is None else lx
        ty = (y1 + y2) / 2 if ly is None else ly
        ax.text(
            tx,
            ty,
            label,
            ha="center",
            va="center",
            fontsize=6.4,
            fontweight="bold",
            color=color,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=color, lw=0.7, alpha=0.96),
            zorder=5,
        )


def plot_fig6_framework(out_dirs: list[Path]) -> None:
    fig, ax = plt.subplots(figsize=(12.2, 5.1), dpi=300)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.03)
    ax.axis("off")

    # Outer containers with clear vertical gap for arrow labels
    ax.add_patch(
        FancyBboxPatch(
            (0.01, 0.56), 0.98, 0.43,
            boxstyle="round,pad=0.008,rounding_size=0.018",
            facecolor="#F8FAFC", edgecolor="#64748B", lw=1.0, ls=":", zorder=1
        )
    )
    ax.text(
        0.025, 0.965,
        "Offline Phase (Zero Gradient): Frozen 4-bit Teacher Feature, Pseudo-Query & Anchor Caching",
        fontsize=8.6, fontweight="bold", color="#334155", va="center", ha="left", zorder=3
    )

    ax.add_patch(
        FancyBboxPatch(
            (0.01, 0.02), 0.98, 0.45,
            boxstyle="round,pad=0.008,rounding_size=0.018",
            facecolor="#F0F9FF", edgecolor="#0369A1", lw=1.0, ls="-", zorder=1
        )
    )
    ax.text(
        0.025, 0.445,
        "Online Phase (8 GB VRAM, Peak 3.67 GB): 4-bit QLoRA Student ColQwen2.5 Adaptation (2.86% Trainable Params)",
        fontsize=8.6, fontweight="bold", color="#0C4A6E", va="center", ha="left", zorder=3
    )

    # Top row boxes (Offline)
    _box(
        ax, 0.025, 0.59, 0.215, 0.33,
        "1. Unlabeled Pool D_U",
        "1,000 train-split VI images\n(334 Info + 334 OCR + 332 Text)\ndHash >= 10 anti-leakage filter\n+ Clean / Mild / Severe views",
        fc="#EFF6FF", ec="#1D4ED8", tc="#1E3A8A", ls="-", t_frac=0.82, b_frac=0.35
    )
    _box(
        ax, 0.275, 0.59, 0.225, 0.33,
        "2. Frozen Teacher ColQwen2.5",
        "vidore/colqwen2.5-v0.2 (4-bit NF4)\nEncodes 1,000 Clean D_U patches\n+ 135 Dev clean & hard negs\n+ 692 Query anchors E_T(q)",
        fc="#ECFDF5", ec="#047857", tc="#065F46", ls="--", t_frac=0.82, b_frac=0.35
    )
    _box(
        ax, 0.535, 0.59, 0.215, 0.33,
        "3. Pseudo-Query Filter",
        "Qwen2.5-VL-3B generates\nVietnamese questions on Clean\nKept if Rank=1 & margin>=0.5:\n557 / 967 (57.6% retained)",
        fc="#FFFBEB", ec="#B45309", tc="#92400E", ls="--", t_frac=0.82, b_frac=0.35
    )
    _box(
        ax, 0.785, 0.59, 0.19, 0.33,
        "Offline FP16 Cache",
        "teacher_clean_embs.pt\npseudo_queries_filtered\nteacher_query_embs.pt\ndev_hard_negatives.json",
        fc="#F3F4F6", ec="#4B5563", tc="#1F2937", ls="-", t_frac=0.82, b_frac=0.35
    )

    # Bottom row boxes (Online) - generous gap between Student (x=0.455) and Loss boxes (x=0.560)
    _box(
        ax, 0.025, 0.045, 0.195, 0.35,
        "Multimodal Batch Sampler",
        "Labeled Dev (n=135 VI):\nClean/Mild/Severe gold page\nUnlabeled D_U (|D_U|=1,000):\n[0.2 Cln, 0.4 Mld, 0.4 Sev]",
        fc="#FFFFFF", ec="#0284C7", tc="#0369A1", ls="-", ts=8.0, bs=6.8, t_frac=0.82, b_frac=0.35
    )
    _box(
        ax, 0.250, 0.045, 0.205, 0.35,
        "4-bit QLoRA Student",
        "ColQwen LoRA adapted\n(59.9M / 2.09B, lr=2e-5)\nGrad ckpt + PagedAdamW8bit\nMax side 512 px, accum=8",
        fc="#E0F2FE", ec="#0369A1", tc="#0C4A6E", ls="-", ts=8.0, bs=6.8, t_frac=0.82, b_frac=0.35
    )
    _box(
        ax, 0.560, 0.235, 0.415, 0.160,
        "L_cons: Bidirectional Patch-MaxSim (Core Winner)",
        "1 - 0.5 * [ mean_i max_j cos(s_i, t_j) + mean_j max_i cos(s_i, t_j) ]",
        fc="#DCFCE7", ec="#15803D", tc="#14532D", ls="-", lw=1.7, ts=7.8, bs=6.6, t_frac=0.72, b_frac=0.28
    )
    _box(
        ax, 0.560, 0.045, 0.415, 0.160,
        "L_sup + lambda_q * L_q-cons (+ optional L_pseudo)",
        "MaxSim InfoNCE (tau=0.07, 16 hard negs) + Anchor (1 - cos(q_S, q_T))",
        fc="#F5F3FF", ec="#6D28D9", tc="#4C1D95", ls="-", ts=7.8, bs=6.6, t_frac=0.72, b_frac=0.28
    )

    # Clean non-overlapping arrows
    _arrow(ax, 0.240, 0.755, 0.275, 0.755)
    _arrow(ax, 0.500, 0.755, 0.535, 0.755)
    _arrow(ax, 0.750, 0.755, 0.785, 0.755)
    _arrow(ax, 0.122, 0.59, 0.122, 0.395, color="#1D4ED8", label="D_U views", lx=0.122, ly=0.515)
    _arrow(ax, 0.220, 0.22, 0.250, 0.22, color="#0369A1")
    _arrow(ax, 0.455, 0.31, 0.560, 0.315, color="#15803D", label="E_S(I_view)", lx=0.507, ly=0.315)
    _arrow(ax, 0.455, 0.13, 0.560, 0.125, color="#6D28D9", label="E_S(q,I)", lx=0.507, ly=0.125)
    _arrow(ax, 0.880, 0.59, 0.880, 0.395, color="#047857", ls="--", label="E_T(I_clean), E_T(q)", lx=0.880, ly=0.515)

    _save_both(fig, out_dirs, "fig6_semisup_framework")


def plot_fig7_ablation_scaling(results_dir: Path, out_dirs: list[Path]) -> None:
    def _load_eval(tag: str) -> dict[str, dict[str, float]]:
        rows = _read_csv(results_dir / f"semi_supervised_eval_{tag}.csv")
        return {
            r["level"]: {
                "vi_r1": float(r["vi_recall@1"]) * 100.0,
                "vi_n5": float(r["vi_ndcg@5"]) * 100.0,
                "en_n5": float(r["en_ndcg@5"]) * 100.0,
            }
            for r in rows
        }

    p3 = _load_eval("p3")
    sup = _load_eval("p3_sup_only_u0")
    cons = _load_eval("p3_cons_only_u1000")
    pseudo = _load_eval("p3_pseudo_only_u1000")
    u250 = _load_eval("p3_full_u250")
    u500 = _load_eval("p3_full_u500")
    u1000 = _load_eval("p3_full_u1000")

    ret_rows = _read_csv(results_dir / "retrieval_summary.csv")
    fz = {
        r["level"]: float(r["vi_ndcg@5"]) * 100.0
        for r in ret_rows
        if r["pipeline"] == "combsum_zscore"
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85), dpi=300)

    # Panel (a): Grouped bar chart with legend cleanly outside/top or lower floor
    levels = ["clean", "mild", "severe"]
    level_labels = ["Clean (1.00x)", "Mild (0.675x)", "Severe (0.40x)"]
    systems = [
        ("P3 Zero-Shot", p3, "#94A3B8"),
        ("F-Z (P2b+P3)*", {l: {"vi_n5": fz[l]} for l in levels}, "#64748B"),
        ("sup_only (u=0)", sup, "#56B4E9"),
        ("cons_only (u=1000)", cons, "#009E73"),
        ("pseudo_only (u=1000)", pseudo, "#E69F00"),
        ("full (u=1000)", u1000, "#CC79A7"),
    ]
    x = np.arange(len(levels))
    w = 0.132
    offsets = np.linspace(-2.5 * w, 2.5 * w, len(systems))

    for idx, (label, data, color) in enumerate(systems):
        vals = [data[l]["vi_n5"] for l in levels]
        hatch = "//" if "F-Z" in label else None
        bars = ax1.bar(
            x + offsets[idx], vals, width=w * 0.90, label=label,
            color=color, edgecolor="#1E293B", linewidth=0.5, hatch=hatch, zorder=3
        )
        for b, v in zip(bars, vals):
            if label == "cons_only (u=1000)":
                ax1.text(
                    b.get_x() + b.get_width() / 2, v + 0.45, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#065F46",
                )
            elif label == "P3 Zero-Shot":
                ax1.text(
                    b.get_x() + b.get_width() / 2 - 0.01, v + 0.45, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=5.8, color="#334155",
                )

    ax1.set_xticks(x)
    ax1.set_xticklabels(level_labels)
    ax1.set_ylabel("Vietnamese Test NDCG@5 (%)")
    ax1.set_ylim(58, 86.5)
    ax1.set_title("(a) Semi-Supervised Ablation Across Noise Levels", fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax1.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.96, fontsize=6.2)

    # Panel (b): Unlabeled Scaling & EN Zero-Forgetting with separated y2 range
    xs = [0, 250, 500, 1000]
    full_sev = [sup["severe"]["vi_n5"], u250["severe"]["vi_n5"], u500["severe"]["vi_n5"], u1000["severe"]["vi_n5"]]
    full_cln = [sup["clean"]["vi_n5"], u250["clean"]["vi_n5"], u500["clean"]["vi_n5"], u1000["clean"]["vi_n5"]]
    full_en = [sup["severe"]["en_n5"], u250["severe"]["en_n5"], u500["severe"]["en_n5"], u1000["severe"]["en_n5"]]

    ax2.plot(xs, full_cln, "s--", color="#CC79A7", lw=1.6, ms=5.2, label="full: Clean VI")
    ax2.plot(xs, full_sev, "o-", color="#D55E00", lw=1.9, ms=5.8, label="full: Severe VI")
    ax2.scatter([1000], [cons["severe"]["vi_n5"]], s=105, marker="*", color="#009E73", edgecolor="#064E3B", zorder=6, label=f"cons_only Severe ({cons['severe']['vi_n5']:.2f}%)")
    ax2.scatter([1000], [cons["clean"]["vi_n5"]], s=68, marker="D", color="#009E73", edgecolor="#064E3B", zorder=6, label=f"cons_only Clean ({cons['clean']['vi_n5']:.2f}%)")
    ax2.axhline(p3["severe"]["vi_n5"], color="#94A3B8", ls=":", lw=1.2, label=f"P3 Zero-Shot Severe ({p3['severe']['vi_n5']:.2f}%)")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(xs, full_en, "^:", color="#004488", lw=1.5, ms=5.0, label="full: EN Severe Ctrl")
    ax2_r.scatter([1000], [cons["severe"]["en_n5"]], s=65, marker="^", color="#0284C7", edgecolor="#0C4A6E", zorder=6, label=f"cons_only EN Ctrl ({cons['severe']['en_n5']:.2f}%)")
    ax2_r.set_ylabel("English Severe Control NDCG@5 (%)", color="#004488")
    ax2_r.tick_params(axis="y", labelcolor="#004488")
    # Place EN 90-93% lower in visual height so 92.47% does NOT collide with cons_only VI 77.85%
    ax2_r.set_ylim(89.5, 99.5)

    for xv, yv in zip(xs, full_sev):
        ax2.annotate(f"{yv:.2f}", (xv, yv), textcoords="offset points", xytext=(0, -11), ha="center", fontsize=6.4, color="#9A3412")
    ax2.annotate(f"{cons['severe']['vi_n5']:.2f}%", (1000, cons["severe"]["vi_n5"]), textcoords="offset points", xytext=(-36, 4), ha="center", fontsize=6.8, fontweight="bold", color="#065F46")
    ax2.annotate(f"{cons['clean']['vi_n5']:.2f}%", (1000, cons["clean"]["vi_n5"]), textcoords="offset points", xytext=(-36, 4), ha="center", fontsize=6.5, fontweight="bold", color="#065F46")

    ax2.set_xticks(xs)
    ax2.set_xlabel("Unlabeled Pool Size |D_U|")
    ax2.set_ylabel("Vietnamese NDCG@5 (%)")
    ax2.set_ylim(67.5, 85.5)
    ax2.set_title("(b) Unlabeled Scaling & EN Zero-Forgetting", fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=5.8, ncol=2, frameon=True, framealpha=0.96)

    fig.tight_layout(w_pad=1.8)
    _save_both(fig, out_dirs, "fig7_semisup_ablation_scaling")


def plot_fig8_domain_and_recovery(results_dir: Path, corpus_file: Path, pages_dir: Path, out_dirs: list[Path]) -> None:
    dom_rows = _read_csv(results_dir / "semi_supervised_per_domain.csv")
    by_key = {(r["tag"], r["level"], r["domain"]): float(r["ndcg@5"]) * 100.0 for r in dom_rows}

    fz_severe_map = {
        "viocrvqa": 88.07,
        "viinfographicvqa": 73.49,
        "vitextvqa": 60.73,
        "orig_vi": 67.11,
        "vidore_infovqa_en": 87.05,
    }

    fig = plt.figure(figsize=(10.8, 4.0), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.26, 1.0], wspace=0.18)
    ax1 = fig.add_subplot(gs[0, 0])

    doms = ["viocrvqa", "viinfographicvqa", "vitextvqa", "orig_vi", "vidore_infovqa_en"]
    dom_labels = ["ViOCRVQA\n(Covers)", "ViInfoVQA\n(VI Info.)", "ViTextVQA\n(Scene Text)", "Orig. VI\n(n=210)", "InfoVQA-EN\n(Control)"]
    x = np.arange(len(doms))
    w = 0.185
    series = [
        ("P3 Zero-Shot", [by_key[("p3", "severe", d)] for d in doms], "#94A3B8"),
        ("F-Z (P2b+P3)*", [fz_severe_map[d] for d in doms], "#64748B"),
        ("sup_only (u=0)", [by_key[("p3_sup_only_u0", "severe", d)] for d in doms], "#56B4E9"),
        ("cons_only (u=1000)", [by_key[("p3_cons_only_u1000", "severe", d)] for d in doms], "#009E73"),
    ]
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for off, (lbl, vals, col) in zip(offsets, series):
        hatch = "//" if "F-Z" in lbl else None
        bars = ax1.bar(x + off, vals, width=w * 0.90, label=lbl, color=col, edgecolor="#1E293B", lw=0.5, hatch=hatch, zorder=3)
        if "cons_only" in lbl:
            for b, v in zip(bars, vals):
                ax1.text(
                    b.get_x() + b.get_width() / 2 + 0.015, v + 0.9, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#065F46",
                )
        elif "P3 Zero-Shot" in lbl:
            for b, v in zip(bars, vals):
                ax1.text(
                    b.get_x() + b.get_width() / 2 - 0.015, v + 0.8, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=5.8, color="#334155",
                )

    ax1.set_xticks(x)
    ax1.set_xticklabels(dom_labels)
    ax1.set_ylabel("Severe Test NDCG@5 (%)")
    ax1.set_ylim(50, 101.5)
    ax1.set_title("(a) Severe Retrieval Gains by Domain", fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.96, fontsize=6.6)

    gs_r = gs[0, 1].subgridspec(2, 1, hspace=0.34)
    cases = [
        (
            "vitextvqa_9739",
            "vitextvqa_111: \"cửa hàng kế bên cửa hàng nguyên hồng tên gì?\"",
            "Severe Noise -> P3: Miss (>20) | sup_only: Miss (>20) | cons_only: Rank 1",
        ),
        (
            "vitextvqa_3771",
            "vitextvqa_092: \"tuyên nguyễn là tên của cửa tiệm chuyên việc gì?\"",
            "Severe Noise -> P3: Miss (>20) | sup_only: Rank 20 | cons_only: Rank 1",
        ),
    ]
    for idx, (img_id, q_txt, rank_txt) in enumerate(cases):
        ax_img = fig.add_subplot(gs_r[idx, 0])
        p = pages_dir / "severe" / "vitextvqa" / f"{img_id}.png"
        if p.exists():
            im = Image.open(p).convert("RGB")
            ax_img.imshow(im)
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        for sp in ax_img.spines.values():
            sp.set_visible(True)
            sp.set_color("#009E73")
            sp.set_linewidth(1.5)
        prefix = "(b) " if idx == 0 else ""
        ax_img.set_title(f"{prefix}{q_txt}\n{rank_txt}", fontsize=6.7, fontweight="bold", color="#065F46", pad=3)

    _save_both(fig, out_dirs, "fig8_semisup_domain_recovery")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--corpus-file", default="data/annotations/benchmark_corpus.csv")
    parser.add_argument("--pages-dir", default="data/pages")
    parser.add_argument(
        "--out-dirs",
        nargs="+",
        default=["paper/viscanrag_complete/figures", "results/figures"],
    )
    args = parser.parse_args()

    out_dirs = [Path(d) for d in args.out_dirs]
    plot_fig6_framework(out_dirs)
    plot_fig7_ablation_scaling(Path(args.results_dir), out_dirs)
    plot_fig8_domain_and_recovery(Path(args.results_dir), Path(args.corpus_file), Path(args.pages_dir), out_dirs)


if __name__ == "__main__":
    main()
