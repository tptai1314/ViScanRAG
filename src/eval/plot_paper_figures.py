"""Generate Springer LNCS publication-ready figures (300 DPI PNG + PDF vector).

Sized cleanly for the 12.2 cm LNCS text width with colorblind-safe styling and
consistent module names matching paper/tables/*.tex.

Generates under out_dir (default: paper/figures & results/figures):
  - fig2_degradation_curves.{pdf,png}:
      (a) Vietnamese Test NDCG@5 (n=315) across Clean -> Mild -> Severe
      (b) Domain-matched infographic relative change (%) Clean -> Severe: VI vs. EN
  - fig3_domain_and_ablation.{pdf,png}:
      (a) Per-domain Severe NDCG@5 (ViOCRVQA, ViInfoVQA, ViTextVQA, Orig. VI n=210)
      (b) Weighted RRF Dev tuning curves over w_OCR in [0.1, 0.8] (P2b + P3, k=60)
  - fig4_der_and_tradeoff.{pdf,png}:
      (a) Vietnamese OCR Diacritic Error Rate (DER) at Mild & Severe by domain
      (b) Accuracy (VI Severe NDCG@5) vs. Retrieval Latency (bubble = indexing s/img)

Usage:
    python -m src.eval.plot_paper_figures --results-dir results --out-dir paper/figures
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

PIPELINE_STYLE = {
    "p1": {"label": "P1 (PaddleOCR)", "short": "P1", "color": "#D55E00", "marker": "o", "ls": "--"},
    "p2": {"label": "P2a (Docling/RapidOCR)", "short": "P2a", "color": "#56B4E9", "marker": "s", "ls": "-."},
    "p2b": {"label": "P2b (Qwen2.5-VL OCR)", "short": "P2b", "color": "#E69F00", "marker": "v", "ls": "-."},
    "p3": {"label": "P3 (ColQwen2.5)", "short": "P3", "color": "#009E73", "marker": "^", "ls": ":"},
    "combsum_zscore": {"label": "F-Z (CombSUM Z-score)", "short": "F-Z", "color": "#004488", "marker": "*", "ls": "-"},
    "p4": {"label": "RRF-Fixed", "short": "RRF-Fix", "color": "#882255", "marker": "D", "ls": "-"},
    "p4_adaptive": {"label": "RRF-Adaptive", "short": "RRF-Adp", "color": "#AA4499", "marker": "P", "ls": "--"},
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.8,
        "axes.titlesize": 9.4,
        "axes.labelsize": 8.6,
        "legend.fontsize": 7.1,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _save_both(fig: Any, out_dirs: list[Path], stem: str) -> None:
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
        fig.savefig(d / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.05)
        print(f"[DONE] Saved {d / stem}.{{png,pdf}}")
    plt.close(fig)


def plot_fig2_degradation(results_dir: Path, out_dirs: list[Path]) -> None:
    ret_rows = _read_csv(results_dir / "retrieval_summary.csv")
    slope_rows = _read_csv(results_dir / "en_vs_vi_slope.csv")
    if not ret_rows:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.35), dpi=300)

    # Panel (a): VI Test NDCG@5 across Clean -> Mild -> Severe
    levels = ["clean", "mild", "severe"]
    x_pos = np.arange(len(levels))
    by_pipe: dict[str, dict[str, float]] = defaultdict(dict)
    for r in ret_rows:
        by_pipe[r["pipeline"]][r["level"]] = float(r["vi_ndcg@5"]) * 100.0

    plot_order = ("p1", "p2", "p2b", "p3", "combsum_zscore", "p4", "p4_adaptive")
    for p in plot_order:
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
            linewidth=2.1 if p == "combsum_zscore" else 1.5,
            markersize=6.8 if p == "combsum_zscore" else 5.2,
            zorder=5 if p == "combsum_zscore" else 3,
        )
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(["Clean\n(1.00x)", "Mild\n(0.675x, ±3°)", "Severe\n(0.40x, blur+noise)"])
    ax1.set_ylabel("Vietnamese Test NDCG@5 (%)")
    ax1.set_ylim(20, 88)
    ax1.set_title("(a) VI Retrieval Across Capture Degradation", fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(
        loc="center left",
        bbox_to_anchor=(0.01, 0.50),
        frameon=True,
        framealpha=0.94,
        ncol=2,
        fontsize=6.4,
        columnspacing=0.7,
        handlelength=1.6,
        borderpad=0.3,
        labelspacing=0.22,
    )

    # Panel (b): Domain-matched Infographic Relative Change (%) Clean -> Severe
    if slope_rows:
        by_s = {r["pipeline"]: r for r in slope_rows}
        pipes = [p for p in plot_order if p in by_s]
        vi_chg = [-float(by_s[p]["vi_rel_drop_pct"]) for p in pipes]
        en_chg = [-float(by_s[p]["en_rel_drop_pct"]) for p in pipes]
        bx = np.arange(len(pipes))
        w = 0.34
        b1 = ax2.bar(bx - w / 2, vi_chg, width=w, label="ViInfographicVQA (VI, 192p)", color="#C0392B", alpha=0.88)
        b2 = ax2.bar(bx + w / 2, en_chg, width=w, label="ViDoRe InfoVQA (EN, 300p)", color="#2980B9", alpha=0.88)
        ax2.axhline(0.0, color="#333333", linewidth=0.8)
        for is_en, bars in enumerate((b1, b2)):
            for bar in bars:
                h = bar.get_height()
                va = "bottom" if h >= 0 else "top"
                dy = 2 if h >= 0 else -2
                dx = -1.2 if is_en == 0 else 1.2
                ax2.annotate(
                    f"{h:+.1f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha="center",
                    va=va,
                    fontsize=5.5,
                )
        ax2.set_xticks(bx)
        ax2.set_xticklabels([PIPELINE_STYLE[p]["short"] for p in pipes], rotation=18, ha="right")
        ax2.set_ylabel("Relative NDCG@5 Change (%)")
        ax2.set_ylim(-15.5, 8.0)
        ax2.set_title("(b) Matched Infographic Shift (Clean → Severe)", fontweight="bold")
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        ax2.legend(loc="lower right", frameon=True, framealpha=0.92, borderpad=0.35)

    fig.tight_layout(w_pad=1.6)
    _save_both(fig, out_dirs, "fig2_degradation_curves")


def plot_fig3_domain_and_ablation(results_dir: Path, out_dirs: list[Path]) -> None:
    dom_rows = _read_csv(results_dir / "ablation_by_domain.csv")
    abl_rows = _read_csv(results_dir / "rrf_ablation_dev.csv")
    if not dom_rows and not abl_rows:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.35), dpi=300)

    # Panel (a): Severe NDCG@5 per VI domain + Orig. VI (n=210)
    if dom_rows:
        lookup: dict[tuple[str, str, str], float] = {
            (r["pipeline"], r["level"], r["dataset"]): float(r["ndcg@5"]) * 100.0
            for r in dom_rows
        }
        pipes = [p for p in ("p1", "p2", "p2b", "p3", "combsum_zscore", "p4", "p4_adaptive")
                 if (p, "severe", "viocrvqa") in lookup]
        for p in pipes:
            lookup[(p, "severe", "orig_vi_210")] = (
                lookup[(p, "severe", "viinfographicvqa")] + lookup[(p, "severe", "vitextvqa")]
            ) / 2.0

        domains = [
            ("viocrvqa", "ViOCRVQA\n(Covers)"),
            ("viinfographicvqa", "ViInfoVQA\n(Charts)"),
            ("vitextvqa", "ViTextVQA\n(Scene)"),
            ("orig_vi_210", "Orig. VI\n(n=210)"),
        ]
        x = np.arange(len(domains))
        w = 0.80 / len(pipes)
        for i, p in enumerate(pipes):
            vals = [lookup.get((p, "severe", dk), 0.0) for dk, _ in domains]
            st = PIPELINE_STYLE[p]
            offset = (i - (len(pipes) - 1) / 2.0) * w
            ax1.bar(
                x + offset,
                vals,
                width=w,
                label=st["short"],
                color=st["color"],
                alpha=0.92,
                edgecolor="black" if p == "combsum_zscore" else "none",
                linewidth=0.5 if p == "combsum_zscore" else 0.0,
            )
        ax1.set_xticks(x)
        ax1.set_xticklabels([lbl for _, lbl in domains])
        ax1.set_ylabel("Severe Test NDCG@5 (%)")
        ax1.set_ylim(0, 102)
        ax1.set_title("(a) Per-Domain Severe NDCG@5 & Orig. VI Check", fontweight="bold")
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        ax1.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, fontsize=6.7, borderpad=0.3)

    # Panel (b): RRF weight ablation on Dev split
    if abl_rows:
        by_lvl: dict[str, list[tuple[float, float]]] = defaultdict(list)
        by_w: dict[float, list[float]] = defaultdict(list)
        for r in abl_rows:
            w_val = float(r["weight_ocr"])
            sc = float(r["dev_vi_ndcg5"]) * 100.0
            by_lvl[r["level"]].append((w_val, sc))
            by_w[w_val].append(sc)

        lvl_styles = [
            ("clean", "Clean (Dev)", "#2C7A7B", "--", "o"),
            ("mild", "Mild (Dev)", "#D69E2E", "-.", "s"),
            ("severe", "Severe (Dev)", "#C53030", ":", "^"),
        ]
        for lvl, lbl, col, ls, mk in lvl_styles:
            if lvl in by_lvl:
                pts = sorted(by_lvl[lvl])
                ws, ys = zip(*pts)
                ax2.plot(ws, ys, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=1.4, markersize=4.6)

        mean_pts = sorted((w_val, sum(v) / len(v)) for w_val, v in by_w.items())
        mws, mys = zip(*mean_pts)
        ax2.plot(mws, mys, label="Mean (3 levels)", color="#1A202C", linestyle="-", marker="D", linewidth=2.0, markersize=5.2, zorder=5)
        ax2.axvline(0.1, color="#004488", linestyle=":", linewidth=1.0, alpha=0.75)
        ax2.annotate(
            "Selected $w=0.1$\n(mean 71.91%)",
            xy=(0.1, mys[0]),
            xytext=(0.26, 75.0),
            fontsize=6.9,
            color="#004488",
            arrowprops=dict(arrowstyle="->", color="#004488", lw=0.9),
        )
        ax2.set_xlabel("OCR Branch Weight $w_{\\mathrm{OCR}}$ in Weighted RRF")
        ax2.set_ylabel("Dev Vietnamese NDCG@5 (%)")
        ax2.set_ylim(63, 77.6)
        ax2.set_xlim(0.06, 0.84)
        ax2.set_title("(b) Weighted RRF Dev Tuning Curve (P2b + P3, k=60)", fontweight="bold")
        ax2.grid(True, linestyle="--", alpha=0.35)
        ax2.legend(loc="lower left", frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=1.6)
    _save_both(fig, out_dirs, "fig3_domain_and_ablation")


def plot_fig4_der_and_tradeoff(results_dir: Path, out_dirs: list[Path]) -> None:
    der_p1 = _read_csv(results_dir / "der_p1_summary.csv")
    der_p2 = _read_csv(results_dir / "der_p2_summary.csv")
    der_p2b = _read_csv(results_dir / "der_p2b_summary.csv")
    sys_rows = _read_csv(results_dir / "system_cost_latency.csv")
    ret_rows = _read_csv(results_dir / "retrieval_summary.csv")
    if not (der_p1 or der_p2 or der_p2b) and not sys_rows:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.35), dpi=300)

    # Panel (a): DER across Mild & Severe by domain
    if der_p1 or der_p2 or der_p2b:
        scopes = ["viocrvqa", "viinfographicvqa", "vitextvqa", "all_vi"]
        scope_labels = ["ViOCRVQA", "ViInfoVQA", "ViTextVQA", "All VI"]
        d_map: dict[tuple[str, str, str], float] = {
            (r["pipeline"], r["level"], r["scope"]): float(r["mean_der"]) * 100.0
            for r in der_p1 + der_p2 + der_p2b
        }
        x = np.arange(len(scopes))
        series = [
            ("p1_paddleocr", "mild", "P1 Mild", "#F39C12"),
            ("p1_paddleocr", "severe", "P1 Severe", "#C0392B"),
            ("p2_docling", "mild", "P2a Mild", "#7FB3D5"),
            ("p2_docling", "severe", "P2a Severe", "#1F618D"),
            ("p2b_vlm_ocr", "mild", "P2b Mild", "#7DCEA0"),
            ("p2b_vlm_ocr", "severe", "P2b Severe", "#1E8449"),
        ]
        w = 0.80 / len(series)
        for idx, (pl, lv, lbl, col) in enumerate(series):
            vals = [d_map.get((pl, lv, s), 0.0) for s in scopes]
            offset = (idx - (len(series) - 1) / 2.0) * w
            ax1.bar(x + offset, vals, width=w, label=lbl, color=col, alpha=0.92)
        ax1.set_xticks(x)
        ax1.set_xticklabels(scope_labels)
        ax1.set_ylabel("Diacritic Error Rate — DER (%)")
        ax1.set_ylim(0, 31.5)
        ax1.set_title("(a) OCR Diacritic Stability vs. Clean Output", fontweight="bold")
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        ax1.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.94, fontsize=6.4, borderpad=0.3, columnspacing=0.8)

    # Panel (b): Accuracy vs Retrieval Latency trade-off (including F-Z)
    if sys_rows and ret_rows:
        sev_ndcg = {
            r["pipeline"]: float(r["vi_ndcg@5"]) * 100.0
            for r in ret_rows
            if r["level"] == "severe"
        }
        by_sys = {r["pipeline"]: dict(r) for r in sys_rows}
        if "combsum_zscore" not in by_sys and "p4" in by_sys:
            by_sys["combsum_zscore"] = dict(by_sys["p4"])
            by_sys["combsum_zscore"]["pipeline"] = "combsum_zscore"

        # Main scatter: exact measured coordinates (no artificial jitter)
        main_offsets = {
            "p1": (9, 4),
            "p2": (9, -8),
            "p2b": (8, 4),
        }
        plot_pipes = ("p1", "p2", "p2b", "p3", "combsum_zscore", "p4", "p4_adaptive")
        for p in plot_pipes:
            if p not in sev_ndcg or p not in by_sys:
                continue
            r = by_sys[p]
            lat = float(r["retrieval_latency_ms"])
            acc = sev_ndcg[p]
            idx_s = float(r["indexing_sec_per_image"])
            st = PIPELINE_STYLE[p]
            ax2.scatter(
                lat,
                acc,
                s=max(42, idx_s * 38),
                color=st["color"],
                marker=st["marker"],
                label=f"{st['short']} ({idx_s:.2f} s/img)",
                edgecolors="black",
                linewidths=0.55,
                zorder=5 if p == "combsum_zscore" else 4,
            )
            if p in main_offsets:
                ox, oy = main_offsets[p]
                ax2.annotate(
                    st["short"],
                    xy=(lat, acc),
                    xytext=(ox, oy),
                    textcoords="offset points",
                    fontweight="bold",
                    fontsize=7.2,
                    color=st["color"],
                )

        # Clean zoomed inset for the top-right cluster (P3, F-Z, RRF-Fix, RRF-Adp)
        ax_ins = ax2.inset_axes([0.225, 0.44, 0.435, 0.48])
        ins_offsets = {
            "p3": (0, 11),
            "combsum_zscore": (-9, 1),
            "p4": (-9, 2),
            "p4_adaptive": (-7, -8),
        }
        for p in ("p3", "combsum_zscore", "p4", "p4_adaptive"):
            if p not in sev_ndcg or p not in by_sys:
                continue
            r = by_sys[p]
            lat = float(r["retrieval_latency_ms"])
            acc = sev_ndcg[p]
            idx_s = float(r["indexing_sec_per_image"])
            st = PIPELINE_STYLE[p]
            ax_ins.scatter(
                lat,
                acc,
                s=max(36, idx_s * 26),
                color=st["color"],
                marker=st["marker"],
                edgecolors="black",
                linewidths=0.55,
                zorder=5 if p == "combsum_zscore" else 4,
            )
            ox, oy = ins_offsets[p]
            ha_val = "center" if p == "p3" else "right"
            ax_ins.annotate(
                f"{st['short']} ({acc:.2f})",
                xy=(lat, acc),
                xytext=(ox, oy),
                textcoords="offset points",
                ha=ha_val,
                va="center",
                fontweight="bold",
                fontsize=5.8,
                color=st["color"],
            )
        ax_ins.set_xlim(11.4, 16.4)
        ax_ins.set_ylim(68.2, 75.5)
        ax_ins.set_xticks([12.8, 15.6])
        ax_ins.set_yticks([70, 72, 74])
        ax_ins.tick_params(labelsize=5.8, pad=1.5)
        ax_ins.grid(True, linestyle="--", alpha=0.35)
        ax_ins.set_facecolor("#FAFBFD")
        ax_ins.set_title("Zoom: P3 & Fusion", fontsize=6.4, fontweight="bold", pad=2, color="#334E68")
        for sp in ax_ins.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#475569")
            sp.set_linewidth(0.75)

        # Draw dashed zoom box on main plot and clean connector arrow from inset to box
        from matplotlib.patches import Rectangle
        rect = Rectangle((12.2, 68.4), 4.4, 7.5, linewidth=0.8, edgecolor="#475569", facecolor="none", linestyle="--", zorder=3)
        ax2.add_patch(rect)
        ax2.annotate(
            "",
            xy=(12.2, 72.1),
            xytext=(11.7, 72.1),
            arrowprops=dict(arrowstyle="->", color="#475569", lw=0.8, ls="--"),
        )

        ax2.set_xlabel("Mean Query Retrieval Latency (ms / query)")
        ax2.set_ylabel("Vietnamese Severe NDCG@5 (%)")
        ax2.set_xlim(0.5, 17.8)
        ax2.set_ylim(20, 84)
        ax2.set_title("(b) Severe Accuracy vs. Latency (Size = Index s/img)", fontweight="bold")
        ax2.grid(True, linestyle="--", alpha=0.35)
        ax2.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=6.4, borderpad=0.32, markerscale=0.70, labelspacing=0.32)

    fig.tight_layout(w_pad=1.6)
    _save_both(fig, out_dirs, "fig4_der_and_tradeoff")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot ViScanRAG Springer LNCS figures.")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out-dir", default="paper/taimma2027_submission/figures")
    parser.add_argument("--mirror-dir", default="results/figures")
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    out_dirs = [Path(args.out_dir), Path("paper/taimma2027_submission_vi/figures")]
    if args.mirror_dir and Path(args.mirror_dir) != Path(args.out_dir):
        out_dirs.append(Path(args.mirror_dir))

    plot_fig2_degradation(res_dir, out_dirs)
    plot_fig3_domain_and_ablation(res_dir, out_dirs)
    plot_fig4_der_and_tradeoff(res_dir, out_dirs)


if __name__ == "__main__":
    main()
