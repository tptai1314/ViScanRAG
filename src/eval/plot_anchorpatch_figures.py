"""Generate Figures 2-6 in cohesive editorial Serif + muted Steel/Sage/Terracotta style.

(Figure 1 is compiled natively in LaTeX TikZ from `fig1_anchorpatch_overview.tex`.)
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


# Editorial academic palette matching TikZ Figure 1
STEEL = "#44729D"
SAGE = "#2D7A56"
PEACH = "#B3623A"
SLATE = "#64748B"
AMBER = "#C0842B"
PLUM = "#7A517B"
SKY = "#5C92BD"
DARK = "#1E293B"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "mathtext.fontset": "stix",
        "font.size": 8.4,
        "axes.titlesize": 9.1,
        "axes.labelsize": 8.2,
        "legend.fontsize": 6.6,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": "#CBD5E1",
        "grid.linewidth": 0.6,
    }
)


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _save(fig: Any, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.07)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.07)
    print(f"[DONE] {out_dir / stem}.{{png,pdf}}")
    plt.close(fig)


def plot_fig2_diacritic_diagnosis(results_dir: Path, out_dir: Path) -> None:
    ret = _read_csv(results_dir / "retrieval_summary.csv")
    d_p1 = _read_csv(results_dir / "ablation_bm25_diacritics_p1.csv")
    d_p2b = _read_csv(results_dir / "ablation_bm25_diacritics_p2b.csv")
    der1 = _read_csv(results_dir / "der_p1_summary.csv")
    der2 = _read_csv(results_dir / "der_p2_summary.csv")
    der2b = _read_csv(results_dir / "der_p2b_summary.csv")

    ret_map = {(r["pipeline"], r["level"]): float(r["vi_ndcg@5"]) * 100 for r in ret}
    bm_p1 = {r["experiment"] + "_" + r["level"]: float(r["vi_ndcg5"]) * 100 for r in d_p1}
    bm_p2b = {r["experiment"] + "_" + r["level"]: float(r["vi_ndcg5"]) * 100 for r in d_p2b}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.65), dpi=300)

    cats = ["P1+BGE-M3", "P1+BM25", "P2b+BGE-M3", "P2b+BM25", "P3 (OCR-Free)"]
    cln = [ret_map[("p1", "clean")], bm_p1["bm25_p1_clean"], ret_map[("p2b", "clean")], bm_p2b["bm25_p2b_clean"], ret_map[("p3", "clean")]]
    sev = [ret_map[("p1", "severe")], bm_p1["bm25_p1_severe"], ret_map[("p2b", "severe")], bm_p2b["bm25_p2b_severe"], ret_map[("p3", "severe")]]
    nod = [bm_p1["bge_p1_no_diacritics_clean_nodiacritics"], bm_p1["bm25_p1_no_diacritics_clean_nodiacritics"], bm_p2b["bge_p2b_no_diacritics_clean_nodiacritics"], bm_p2b["bm25_p2b_no_diacritics_clean_nodiacritics"], np.nan]

    x = np.arange(len(cats))
    w = 0.25
    ax1.bar(x - w, cln, width=w * 0.90, label="Clean Input", color="#8CB4D8", edgecolor=STEEL, lw=0.8)
    ax1.bar(x, sev, width=w * 0.90, label="Severe Noise (0.40x)", color="#E6C280", edgecolor=AMBER, lw=0.8)
    ax1.bar(x[:4] + w, nod[:4], width=w * 0.90, label="Clean w/o Diacritics", color="#E8B9A4", edgecolor=PEACH, lw=0.8, hatch="///")

    ax1.annotate("-35.74 pp\n(4.4x Severe)", xy=(2 + w, nod[2]), xytext=(2 + w - 0.15, 56),
                 arrowprops=dict(arrowstyle="->", color=PEACH, lw=1.2), fontsize=6.5, fontweight="bold", color=PEACH, ha="center")
    ax1.text(4, sev[4] + 1.5, f"{sev[4]:.1f}%", ha="center", fontsize=6.7, fontweight="bold", color=SAGE)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, rotation=13, ha="right")
    ax1.set_ylabel("Vietnamese Test NDCG@5 (%)")
    ax1.set_ylim(20, 86)
    ax1.set_title("(a) Document Diacritic Loss vs. Capture Noise", fontweight="bold")
    ax1.grid(axis="y", ls="--", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=6.3, frameon=True, edgecolor="#CBD5E1")

    def _der_dict(rows: list[dict[str, Any]]) -> dict[tuple[str, str], float]:
        return {(r["level"], r["scope"]): float(r["mean_der"]) * 100 for r in rows}

    m1, m2, m2b = _der_dict(der1), _der_dict(der2), _der_dict(der2b)
    scopes = ["viocrvqa", "viinfographicvqa", "vitextvqa", "all_vi"]
    slabels = ["ViOCRVQA", "ViInfoVQA", "ViTextVQA", "All VI"]
    xs = np.arange(len(scopes))
    w2 = 0.25
    s1 = [m1[("severe", s)] for s in scopes]
    s2 = [m2[("severe", s)] for s in scopes]
    s2b = [m2b[("severe", s)] for s in scopes]

    ax2.bar(xs - w2, s1, width=w2 * 0.90, label="P1 (PaddleOCR Severe)", color="#E8B9A4", edgecolor=PEACH, lw=0.8)
    ax2.bar(xs, s2, width=w2 * 0.90, label="P2a (Docling/RapidOCR Severe)", color="#BBD4EC", edgecolor=STEEL, lw=0.8)
    bars2b = ax2.bar(xs + w2, s2b, width=w2 * 0.90, label="P2b (Qwen2.5-VL OCR Severe)", color="#A8D8BE", edgecolor=SAGE, lw=0.8)
    for b, v in zip(bars2b, s2b):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=SAGE)

    ax2.set_xticks(xs)
    ax2.set_xticklabels(slabels)
    ax2.set_ylabel("Word-Level Diacritic Error Rate (%)")
    ax2.set_ylim(0, 26)
    ax2.set_title("(b) Severe-Noise Diacritic Error Rate (DER) by Domain", fontweight="bold")
    ax2.grid(axis="y", ls="--", alpha=0.45)
    ax2.legend(loc="upper right", fontsize=6.3, frameon=True, edgecolor="#CBD5E1")

    fig.tight_layout(w_pad=1.6)
    _save(fig, out_dir, "fig2_diacritic_and_error_diagnosis")


def plot_fig3_main_and_pareto(results_dir: Path, out_dir: Path) -> None:
    ret = _read_csv(results_dir / "retrieval_summary.csv")
    lat = {r["pipeline"]: r for r in _read_csv(results_dir / "system_cost_latency.csv")}
    semi = {}
    for tag in ("p3", "p3_sup_only_u0", "p3_cons_only_u1000"):
        for r in _read_csv(results_dir / f"semi_supervised_eval_{tag}.csv"):
            semi[(tag, r["level"])] = (float(r["vi_ndcg@5"]) * 100, float(r["index_sec_per_img"]), float(r["query_ms"]))
    ms = {r["level"]: r for r in _read_csv(results_dir / "semi_supervised_multiseed_doc3750.csv")}

    by_p = {(r["pipeline"], r["level"]): float(r["vi_ndcg@5"]) * 100 for r in ret}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.75), dpi=300)

    levels = ["clean", "mild", "severe"]
    x = np.arange(3)
    curves = [
        ("P1 (PaddleOCR)", [by_p[("p1", l)] for l in levels], PEACH, "o", "--", 1.35),
        ("P2a (Docling/RapidOCR)", [by_p[("p2", l)] for l in levels], SLATE, "s", "-.", 1.35),
        ("P2b (Qwen2.5-VL OCR)", [by_p[("p2b", l)] for l in levels], AMBER, "v", "-.", 1.45),
        ("P3 (Zero-Shot, 12GB)", [by_p[("p3", l)] for l in levels], "#7A828C", "^", ":", 1.45),
        ("F-Z (P2b+P3 Z-Score)", [by_p[("combsum_zscore", l)] for l in levels], STEEL, "*", "-", 1.7),
        ("sup_only QLoRA (u=0)", [semi[("p3_sup_only_u0", l)][0] for l in levels], SKY, "D", "--", 1.5),
        ("AnchorPatch u=1k (1 seed)", [semi[("p3_cons_only_u1000", l)][0] for l in levels], "#6BB08C", "h", "--", 1.55),
    ]
    for lbl, ys, c, m, ls, lw in curves:
        ax1.plot(x, ys, label=lbl, color=c, marker=m, ls=ls, lw=lw, ms=4.6)

    ms_y = [float(ms[l]["vi_ndcg5_mean"]) * 100 for l in levels]
    ms_sd = [float(ms[l]["vi_ndcg5_std"]) * 100 for l in levels]
    ax1.errorbar(
        x, ms_y, yerr=ms_sd, label="AnchorPatch u=3.75k (3 seeds)",
        color=SAGE, marker="P", ls="-", lw=2.3, ms=6.4, capsize=3.0, zorder=6,
    )
    for xv, yv, sd in zip(x, ms_y, ms_sd):
        ax1.annotate(f"{yv:.2f}±{sd:.2f}%", (xv, yv), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=6.2, fontweight="bold", color=SAGE)

    ax1.set_xticks(x)
    ax1.set_xticklabels(["Clean\n(1.00x)", "Mild\n(0.675x)", "Severe\n(0.40x)"])
    ax1.set_ylabel("Vietnamese Test NDCG@5 (%)")
    ax1.set_ylim(20, 91)
    ax1.set_title("(a) Retrieval Across All Baselines & Adapted Models", fontweight="bold")
    ax1.grid(axis="y", ls="--", alpha=0.45)
    ax1.legend(loc="center left", bbox_to_anchor=(0.01, 0.42), ncol=2, fontsize=5.5, frameon=True, framealpha=0.96, edgecolor="#CBD5E1")

    sev_ms = float(ms["severe"]["vi_ndcg5_mean"]) * 100
    sev_sd = float(ms["severe"]["vi_ndcg5_std"]) * 100
    pts = [
        ("P2a (1.75s)", float(lat["p2"]["indexing_sec_per_image"]), by_p[("p2", "severe")], SLATE, "s", (0, 8)),
        ("P1 (4.24s)", float(lat["p1"]["indexing_sec_per_image"]), by_p[("p1", "severe")], PEACH, "o", (-14, 8)),
        ("P2b (2.62s)", float(lat["p2b"]["indexing_sec_per_image"]), by_p[("p2b", "severe")], AMBER, "v", (0, -13)),
        ("P3 12GB (0.38s)", float(lat["p3"]["indexing_sec_per_image"]), by_p[("p3", "severe")], "#7A828C", "^", (-2, -14)),
        ("P3 8GB (0.57s)", semi[("p3", "severe")][1], semi[("p3", "severe")][0], "#94A3B8", "^", (42, -5)),
        ("F-Z Fusion (3.00s)", float(lat["p4"]["indexing_sec_per_image"]), by_p[("combsum_zscore", "severe")], STEEL, "*", (0, 8)),
        ("sup_only (0.57s)", semi[("p3_sup_only_u0", "severe")][1], semi[("p3_sup_only_u0", "severe")][0], SKY, "D", (46, -8)),
        ("AnchorPatch u=1k", semi[("p3_cons_only_u1000", "severe")][1], semi[("p3_cons_only_u1000", "severe")][0], "#6BB08C", "h", (54, -2)),
        (f"AnchorPatch u=3.75k\n(0.57s, {sev_ms:.2f}±{sev_sd:.2f}%)", 0.57, sev_ms, SAGE, "P", (64, 7)),
    ]
    for lbl, sx, sy, c, m, off in pts:
        is_best = "u=3.75k" in lbl
        sz = 125 if is_best else 64
        ax2.scatter([sx], [sy], s=sz, color=c, marker=m, edgecolor=DARK, lw=0.7, zorder=5)
        ax2.annotate(lbl, (sx, sy), textcoords="offset points", xytext=off, ha="center",
                     fontsize=6.0 if not is_best else 6.4,
                     fontweight="bold" if is_best else "normal",
                     color=SAGE if is_best else DARK)

    ax2.annotate("5.3x faster & +5.45 pp\nover F-Z Fusion",
                 xy=(0.74, sev_ms - 0.1), xytext=(2.45, 48.0),
                 arrowprops=dict(arrowstyle="->", color=SAGE, lw=1.25, connectionstyle="arc3,rad=0.14"),
                 fontsize=6.3, fontweight="bold", color=SAGE, ha="center",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#DCF0E6", ec=SAGE, lw=0.8))
    ax2.set_xlabel("Indexing Time per Page Image (s/img, Lower is Faster)")
    ax2.set_ylabel("Severe VI Test NDCG@5 (%)")
    ax2.set_xlim(0.0, 4.7)
    ax2.set_ylim(22, 88)
    ax2.set_title("(b) Accuracy-Speed Pareto Frontier (Severe Noise)", fontweight="bold")
    ax2.grid(True, ls="--", alpha=0.45)

    fig.tight_layout(w_pad=1.7)
    _save(fig, out_dir, "fig3_main_comparison_and_pareto")


def plot_fig4_drift_and_scaling(results_dir: Path, out_dir: Path) -> None:
    def _load(tag: str) -> dict[str, dict[str, float]]:
        return {
            r["level"]: {"vi_n5": float(r["vi_ndcg@5"]) * 100, "en_n5": float(r["en_ndcg@5"]) * 100}
            for r in _read_csv(results_dir / f"semi_supervised_eval_{tag}.csv")
        }

    p3 = _load("p3")
    sup = _load("p3_sup_only_u0")
    cons = _load("p3_cons_only_u1000")
    pseudo = _load("p3_pseudo_only_u1000")
    u250 = _load("p3_full_u250")
    u500_f = _load("p3_full_u500")
    u1000_f = _load("p3_full_u1000")

    c500 = _load("p3_cons_only_u500")
    c1000_r = _load("p3_cons_only_u1000_r025")
    c2500_r = _load("p3_cons_only_u2500")
    c5000_r = _load("p3_cons_only_u5000")
    ms = {r["level"]: r for r in _read_csv(results_dir / "semi_supervised_multiseed_doc3750.csv")}
    ms_cln = float(ms["clean"]["vi_ndcg5_mean"]) * 100
    ms_cln_sd = float(ms["clean"]["vi_ndcg5_std"]) * 100
    ms_sev = float(ms["severe"]["vi_ndcg5_mean"]) * 100
    ms_sev_sd = float(ms["severe"]["vi_ndcg5_std"]) * 100
    ms_en_sev = float(ms["severe"]["en_ndcg5_mean"]) * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.75), dpi=300)

    labels = [
        "Zero-Shot\nP3",
        "cons_only\n(No Anchor)",
        "full\n(No Anchor)",
        "sup_only\n(u=0)",
        "cons_only\n(u=1k)",
        "pseudo_only\n(u=1k)",
        "full\n(u=1k)",
        "cons_only\n(u=3.75k, 3sd)",
    ]
    cln_vals = [p3["clean"]["vi_n5"], 7.38, 1.56, sup["clean"]["vi_n5"], cons["clean"]["vi_n5"], pseudo["clean"]["vi_n5"], u1000_f["clean"]["vi_n5"], ms_cln]
    sev_vals = [p3["severe"]["vi_n5"], 6.93, np.nan, sup["severe"]["vi_n5"], cons["severe"]["vi_n5"], pseudo["severe"]["vi_n5"], u1000_f["severe"]["vi_n5"], ms_sev]
    cln_err = [0, 0, 0, 0, 0, 0, 0, ms_cln_sd]
    sev_err = [0, 0, 0, 0, 0, 0, 0, ms_sev_sd]

    x = np.arange(len(labels))
    w = 0.36
    c_fill = ["#CBD5E1", "#E8B9A4", "#E8B9A4", "#BBD4EC", "#C2E3D0", "#E6C280", "#D3BFD6", "#7DC49D"]
    c_edge = [SLATE, PEACH, PEACH, STEEL, SAGE, AMBER, PLUM, SAGE]

    ax1.bar(x - w / 2, cln_vals, yerr=cln_err, capsize=2.2, width=w, color=c_fill, edgecolor=c_edge, lw=0.8, label="Clean VI NDCG@5")
    ax1.bar(x + w / 2, [0 if np.isnan(v) else v for v in sev_vals], yerr=sev_err, capsize=2.2, width=w, color=c_fill, edgecolor=c_edge, lw=0.8, alpha=0.65, hatch="///", label="Severe VI NDCG@5")

    ax1.annotate("Orthogonal Query Drift\n(cos=0.35, Collapse)", xy=(1.5, 9), xytext=(1.7, 45),
                 arrowprops=dict(arrowstyle="->", color=PEACH, lw=1.2),
                 fontsize=6.2, fontweight="bold", color=PEACH, ha="center",
                 bbox=dict(boxstyle="round,pad=0.20", fc="#FDF3EE", ec=PEACH, lw=0.8))
    ax1.text(7 - w / 2 - 0.04, ms_cln + 1.5, f"{ms_cln:.1f}", ha="center", fontsize=6.0, fontweight="bold", color=SAGE)
    ax1.text(7 + w / 2 + 0.04, ms_sev + 1.5, f"{ms_sev:.1f}", ha="center", fontsize=6.0, fontweight="bold", color=SAGE)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=5.9, rotation=18, ha="right")
    ax1.set_ylabel("Vietnamese Test NDCG@5 (%)")
    ax1.set_ylim(0, 95)
    ax1.set_title("(a) Query Drift Collapse vs. AnchorPatch Scaling", fontweight="bold")
    ax1.grid(axis="y", ls="--", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=6.0, frameon=True, edgecolor="#CBD5E1")

    # Panel (b): Unlabeled Scaling up to 5,000 images comparing regimes on Severe VI NDCG@5
    x_doc = [0, 500, 1000, 3750]
    y_doc = [sup["severe"]["vi_n5"], c500["severe"]["vi_n5"], cons["severe"]["vi_n5"], ms_sev]
    e_doc = [0, 0, 0, ms_sev_sd]

    x_full = [0, 250, 500, 1000]
    y_full = [sup["severe"]["vi_n5"], u250["severe"]["vi_n5"], u500_f["severe"]["vi_n5"], u1000_f["severe"]["vi_n5"]]

    x_mix = [500, 1000, 2500, 5000]
    y_mix = [c500["severe"]["vi_n5"], c1000_r["severe"]["vi_n5"], c2500_r["severe"]["vi_n5"], c5000_r["severe"]["vi_n5"]]

    ax2.errorbar(x_doc, y_doc, yerr=e_doc, fmt="o-", color=SAGE, lw=2.2, ms=6.2, capsize=3.0, label="In-Domain Docs (balanced, cons_only)", zorder=6)
    ax2.plot(x_full, y_full, "s--", color=PLUM, lw=1.6, ms=5.0, label="full (+pseudo-queries, dilution >250)")
    ax2.plot(x_mix, y_mix, "^-.", color=PEACH, lw=1.6, ms=5.2, label="Mixed (+OpenViVQA) & Dev r=0.25")
    ax2.axhline(p3["severe"]["vi_n5"], color="#94A3B8", ls=":", lw=1.2, label=f"P3 Zero-Shot Severe ({p3['severe']['vi_n5']:.2f}%)")

    ax2.annotate(f"{y_doc[0]:.2f}", (0, y_doc[0]), textcoords="offset points", xytext=(8, -12), ha="center", fontsize=6.0, fontweight="bold", color=SAGE)
    ax2.annotate(f"{y_doc[1]:.2f}", (500, y_doc[1]), textcoords="offset points", xytext=(14, 7), ha="center", fontsize=6.0, fontweight="bold", color=SAGE)
    ax2.annotate(f"{y_doc[2]:.2f}", (1000, y_doc[2]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=6.1, fontweight="bold", color=SAGE)
    ax2.annotate(f"{ms_sev:.2f}±{ms_sev_sd:.2f}%", (3750, ms_sev), textcoords="offset points", xytext=(-6, 11), ha="center", fontsize=6.3, fontweight="bold", color=SAGE)
    ax2.annotate(f"{c5000_r['severe']['vi_n5']:.2f}%", (5000, c5000_r["severe"]["vi_n5"]), textcoords="offset points", xytext=(-12, -12), ha="center", fontsize=6.1, color=PEACH)
    ax2.annotate("EN Ctrl: 92.16±0.31%\n(Zero forgetting)", xy=(3750, ms_sev - 0.5), xytext=(2900, 72.1),
                 arrowprops=dict(arrowstyle="->", color=STEEL, lw=1.0),
                 fontsize=5.9, fontweight="bold", color=STEEL, ha="center",
                 bbox=dict(boxstyle="round,pad=0.18", fc="#EEF5FB", ec=STEEL, lw=0.7))

    ax2.set_xticks([0, 500, 1000, 2500, 3750, 5000])
    ax2.set_xticklabels(["0", "500", "1k", "2.5k", "3.75k", "5k"])
    ax2.set_xlabel("Unlabeled Pool Size |D_U|")
    ax2.set_ylabel("Severe VI Test NDCG@5 (%)")
    ax2.set_ylim(68.0, 82.8)
    ax2.set_title("(b) Unlabeled Scaling Regimes (0 to 5,000 Images)", fontweight="bold")
    ax2.grid(axis="y", ls="--", alpha=0.45)
    ax2.legend(loc="lower left", fontsize=5.6, frameon=True, framealpha=0.96, edgecolor="#CBD5E1")

    fig.tight_layout(w_pad=1.6)
    _save(fig, out_dir, "fig4_drift_ablation_scaling")


def plot_fig5_domain_and_crosslingual(results_dir: Path, out_dir: Path) -> None:
    dom_rows = _read_csv(results_dir / "semi_supervised_per_domain.csv")
    ab_dom = _read_csv(results_dir / "ablation_by_domain.csv")
    slope_rows = _read_csv(results_dir / "en_vs_vi_slope.csv")
    ms = {r["level"]: r for r in _read_csv(results_dir / "semi_supervised_multiseed_doc3750.csv")}

    by_semi = {(r["tag"], r["level"], r["domain"]): float(r["ndcg@5"]) * 100 for r in dom_rows}
    by_ab = defaultdict(dict)
    for r in ab_dom:
        if r.get("level") == "severe":
            by_ab[r["pipeline"]][r["dataset"]] = float(r["ndcg@5"]) * 100

    fz_sev = {
        "viocrvqa": by_ab["combsum_zscore"]["viocrvqa"],
        "viinfographicvqa": by_ab["combsum_zscore"]["viinfographicvqa"],
        "vitextvqa": by_ab["combsum_zscore"]["vitextvqa"],
        "orig_vi": 0.5 * (by_ab["combsum_zscore"]["viinfographicvqa"] + by_ab["combsum_zscore"]["vitextvqa"]),
        "vidore_infovqa_en": by_ab["combsum_zscore"]["vidore_infovqa_en"],
    }
    p2b_sev = {
        "viocrvqa": by_ab["p2b"]["viocrvqa"],
        "viinfographicvqa": by_ab["p2b"]["viinfographicvqa"],
        "vitextvqa": by_ab["p2b"]["vitextvqa"],
        "orig_vi": 0.5 * (by_ab["p2b"]["viinfographicvqa"] + by_ab["p2b"]["vitextvqa"]),
        "vidore_infovqa_en": by_ab["p2b"]["vidore_infovqa_en"],
    }
    ms_sev_map = {
        "viocrvqa": float(ms["severe"]["viocr_ndcg5_mean"]) * 100,
        "viinfographicvqa": float(ms["severe"]["viinfo_ndcg5_mean"]) * 100,
        "vitextvqa": float(ms["severe"]["vitext_ndcg5_mean"]) * 100,
        "orig_vi": 0.5 * (float(ms["severe"]["viinfo_ndcg5_mean"]) + float(ms["severe"]["vitext_ndcg5_mean"])) * 100,
        "vidore_infovqa_en": float(ms["severe"]["en_ndcg5_mean"]) * 100,
    }
    ms_std_map = {
        "viocrvqa": float(ms["severe"]["viocr_ndcg5_std"]) * 100,
        "viinfographicvqa": float(ms["severe"]["viinfo_ndcg5_std"]) * 100,
        "vitextvqa": float(ms["severe"]["vitext_ndcg5_std"]) * 100,
        "orig_vi": 0.5 * (float(ms["severe"]["viinfo_ndcg5_std"]) + float(ms["severe"]["vitext_ndcg5_std"])) * 100,
        "vidore_infovqa_en": float(ms["severe"]["en_ndcg5_std"]) * 100,
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.65), dpi=300)

    doms = ["viocrvqa", "viinfographicvqa", "vitextvqa", "orig_vi", "vidore_infovqa_en"]
    dlabels = ["ViOCRVQA\n(Covers)", "ViInfoVQA\n(VI Charts)", "ViTextVQA\n(Scene Text)", "Orig. VI\n(n=210)", "InfoVQA-EN\n(Control)"]
    x = np.arange(len(doms))
    w = 0.165
    series = [
        ("P2b (VLM-OCR)", [p2b_sev[d] for d in doms], None, "#E6C280", AMBER),
        ("P3 Zero-Shot", [by_semi[("p3", "severe", d)] for d in doms], None, "#CBD5E1", SLATE),
        ("F-Z (P2b+P3)", [fz_sev[d] for d in doms], None, "#8CB4D8", STEEL),
        ("sup_only (u=0)", [by_semi[("p3_sup_only_u0", "severe", d)] for d in doms], None, "#BBD4EC", SKY),
        ("AnchorPatch u=3.75k", [ms_sev_map[d] for d in doms], [ms_std_map[d] for d in doms], "#A8D8BE", SAGE),
    ]
    offs = [-2 * w, -w, 0, w, 2 * w]
    for off, (lbl, vals, errs, fc, ec) in zip(offs, series):
        bars = ax1.bar(x + off, vals, yerr=errs, capsize=2.0 if errs else 0, width=w * 0.90, label=lbl, color=fc, edgecolor=ec, lw=0.75)
        if "AnchorPatch" in lbl:
            for b, v in zip(bars, vals):
                ax1.text(b.get_x() + b.get_width() / 2 + 0.02, v + 1.1, f"{v:.1f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=SAGE)

    ax1.set_xticks(x)
    ax1.set_xticklabels(dlabels)
    ax1.set_ylabel("Severe Test NDCG@5 (%)")
    ax1.set_ylim(38, 103)
    ax1.set_title("(a) Severe Retrieval Accuracy Across Domains", fontweight="bold")
    ax1.grid(axis="y", ls="--", alpha=0.45)
    ax1.legend(loc="upper center", ncol=3, fontsize=5.7, frameon=True, edgecolor="#CBD5E1")

    sl_by_p = {r["pipeline"]: r for r in slope_rows}
    ms_vi_cln = float(ms["clean"]["viinfo_ndcg5_mean"])
    ms_vi_sev = float(ms["severe"]["viinfo_ndcg5_mean"])
    ms_en_cln = float(ms["clean"]["en_ndcg5_mean"])
    ms_en_sev = float(ms["severe"]["en_ndcg5_mean"])
    cons_vi_rel = 100.0 * (ms_vi_sev - ms_vi_cln) / ms_vi_cln
    cons_en_rel = 100.0 * (ms_en_sev - ms_en_cln) / ms_en_cln

    pipes = ["P1\n(Paddle)", "P2a\n(Docling)", "P2b\n(VLM-OCR)", "P3\n(Zero-Shot)", "F-Z\n(Fusion)", "AnchorPatch\n(u=3.75k)"]
    keys = ["p1", "p2", "p2b", "p3", "combsum_zscore"]
    vi_rel = [-float(sl_by_p[k]["vi_rel_drop_pct"]) for k in keys] + [cons_vi_rel]
    en_rel = [-float(sl_by_p[k]["en_rel_drop_pct"]) for k in keys] + [cons_en_rel]

    px = np.arange(len(pipes))
    pw = 0.34
    ax2.bar(px - pw / 2, vi_rel, width=pw * 0.90, label="ViInfographicVQA (VI, 192p)", color="#A8D8BE", edgecolor=SAGE, lw=0.8)
    ax2.bar(px + pw / 2, en_rel, width=pw * 0.90, label="ViDoRe InfoVQA (EN, 300p)", color="#BBD4EC", edgecolor=STEEL, lw=0.8)
    ax2.axhline(0, color="#334155", lw=0.9)
    ax2.set_xticks(px)
    ax2.set_xticklabels(pipes, fontsize=6.5)
    ax2.set_ylabel("Clean -> Severe Relative Change (%)")
    ax2.set_ylim(-15.5, 7.5)
    ax2.set_title("(b) Infographic Degradation Slope: VI vs. EN", fontweight="bold")
    ax2.grid(axis="y", ls="--", alpha=0.45)
    ax2.legend(loc="lower right", fontsize=6.2, frameon=True, edgecolor="#CBD5E1")

    fig.tight_layout(w_pad=1.6)
    _save(fig, out_dir, "fig5_domain_and_crosslingual")


def plot_fig6_qualitative(pages_dir: Path, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.65), dpi=300)
    cases = [
        (
            "vitextvqa_13499",
            "(a) OCR Diacritic Collapse (DER = 1.00)\nvitextvqa_021: \"quán ăn đào duy từ...\"\nP1 Clean: 'SUN DÁO...' | P1 Sev: 'DÀO DUY TU SUÒN'\nAll off-the-shelf models miss Top-1",
            PEACH,
        ),
        (
            "vitextvqa_9739",
            "(b) Scene-Text Recovery Case 1\nvitextvqa_111: \"cửa hàng kế bên nguyên hồng...\"\nSevere -> Zero-Shot P3: Miss (>20)\nsup_only: Miss (>20) | cons_only: Rank 1",
            SAGE,
        ),
        (
            "vitextvqa_3771",
            "(c) Scene-Text Recovery Case 2\nvitextvqa_092: \"tuyên nguyễn chuyên việc gì?\"\nSevere -> Zero-Shot P3: Miss (>20)\nsup_only: Rank 20 | cons_only: Rank 1",
            SAGE,
        ),
    ]
    for ax, (img_id, title, ec) in zip(axes, cases):
        p = pages_dir / "severe" / "vitextvqa" / f"{img_id}.png"
        if p.exists():
            im = Image.open(p).convert("RGB")
            tw, th = 640, 480
            im.thumbnail((tw, th), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", (tw, th), (248, 250, 252))
            canvas.paste(im, ((tw - im.width) // 2, (th - im.height) // 2))
            ax.imshow(canvas)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(ec)
            sp.set_linewidth(1.4)
        ax.set_title(title, fontsize=6.7, fontweight="bold", color=DARK, pad=5)

    fig.tight_layout(w_pad=1.2)
    _save(fig, out_dir, "fig6_qualitative_diagnosis")


def main() -> None:
    results_dir = Path("results")
    pages_dir = Path("data/pages")
    out_dir = Path("paper/viscanrag_journal/figures")
    plot_fig2_diacritic_diagnosis(results_dir, out_dir)
    plot_fig3_main_and_pareto(results_dir, out_dir)
    plot_fig4_drift_and_scaling(results_dir, out_dir)
    plot_fig5_domain_and_crosslingual(results_dir, out_dir)
    plot_fig6_qualitative(pages_dir, out_dir)


if __name__ == "__main__":
    main()
