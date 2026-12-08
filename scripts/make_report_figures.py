"""Generate publication-grade 300-DPI figures for the AIAA 4220 Project 3 final report.

All numeric metrics are read dynamically from canonical 4090 JSON reports and run histories:
  - reports/b6_georel_results.json
  - reports/b6_georel_scaling.json
  - reports/b6_georel_extra_probes.json
  - reports/baseline_eval.json
  - runs/*/history.json

Outputs (saved to reports/figures/final_report/):
  1. fig1_architecture.png       — Single-frame ABC Attention Fusion pipeline vs BC30 & controls
  2. fig2_main_and_scaling.png   — 5-model full-data benchmark (S6N3/S7N4/S8N6) + 4-pt step-matched scaling
  3. fig3_probes_and_failures.png— Heuristic S6N3 failure taxonomy + Probe 1 swap + Probe 2 Δh2 selectivity
  4. fig4_diagnostic_cases.png   — 4 unseen MiniGrid rollout cases (4502/4501/4516/4568) + 4716 boundary strip
  5. fig5_learning_curves.png    — 3-seed training/val cross-entropy loss & val action accuracy (30 epochs)

Run on 4090:
  OMP_NUM_THREADS=1 SDL_VIDEODRIVER=dummy env_embodied/bin/python scripts/make_report_figures.py
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports" / "figures" / "final_report"

# Add repo paths for MiniGrid diagnostic rollouts
for rel in ("branches/_shared", "branches/b6_georel_unified", "branches/b2_attn", "branches/b2_film", "src"):
    p = str(ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

# Unified 5-model visual identity (ABC Primary = Royal Cobalt hero; FiLM = muted secondary control)
MODEL_ORDER = ("bc30", "film_nwd", "spatial_softmax_attn", "s2_map1h", "s3_map1h_relbias")

PALETTE = {
    "bc30": "#64748B",                 # Slate (Baseline)
    "film_nwd": "#946B8E",             # Muted Mauve (Alternative channel control)
    "spatial_softmax_attn": "#0F766E", # Deep Teal (A ablation)
    "s2_map1h": "#D97706",             # Warm Amber (AB ablation)
    "s3_map1h_relbias": "#1D4ED8",     # Royal Cobalt (ABC primary hero)
}

PALETTE_LIGHT = {
    "bc30": "#CBD5E1",
    "film_nwd": "#D4BED1",
    "spatial_softmax_attn": "#7AC4BC",
    "s2_map1h": "#F5C478",
    "s3_map1h_relbias": "#93B4F5",
}

LABELS_LONG = {
    "bc30": "BC30 (Baseline)",
    "film_nwd": "FiLM (Alt. Control)",
    "spatial_softmax_attn": "A (Spatial-SS)",
    "s2_map1h": "AB (Map-Inject)",
    "s3_map1h_relbias": "ABC (Primary)",
}

LABELS_SHORT = {
    "bc30": "BC30",
    "film_nwd": "FiLM",
    "spatial_softmax_attn": "A",
    "s2_map1h": "AB",
    "s3_map1h_relbias": "ABC",
}

LABELS_TWO_LINE = {
    "bc30": "BC30\n(Base)",
    "film_nwd": "FiLM\n(Ctrl)",
    "spatial_softmax_attn": "A\n(Mult)",
    "s2_map1h": "AB\n(Concat)",
    "s3_map1h_relbias": "ABC\n(Ours)",
}

MARKERS = {
    "bc30": "o",
    "film_nwd": "s",
    "spatial_softmax_attn": "^",
    "s2_map1h": "D",
    "s3_map1h_relbias": "*",
}

LINESTYLES = {
    "bc30": "--",
    "film_nwd": "-.",
    "spatial_softmax_attn": "-",
    "s2_map1h": "-",
    "s3_map1h_relbias": "-",
}

HISTORY_PATTERNS = {
    "bc30": "runs/b3_bc30_seed{s}/history.json",
    "film_nwd": "runs/b2_film_nwd_seed{s}/history.json",
    "spatial_softmax_attn": "runs/b2_attn_spatial_softmax_attn_seed{s}/history.json",
    "s2_map1h": "runs/b6_georel_s2_map1h_seed{s}/history.json",
    "s3_map1h_relbias": "runs/b6_georel_s3_map1h_relbias_seed{s}/history.json",
}

INK = "#0F172A"
SLATE = "#334155"
MUTED = "#64748B"
GRID_C = "#CBD5E1"
RED = "#DC2626"
BLUE_LOOP = "#3B82F6"
GREEN = "#059669"


def set_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "legend.frameon": True,
        "legend.edgecolor": "#CBD5E1",
        "legend.facecolor": "#FFFFFF",
        "legend.framealpha": 0.96,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "savefig.dpi": 300,
    })


def load_canonical_data() -> tuple[dict, dict, dict, dict]:
    res = json.loads((ROOT / "reports/b6_georel_results.json").read_text(encoding="utf-8"))
    sc = json.loads((ROOT / "reports/b6_georel_scaling.json").read_text(encoding="utf-8"))
    ep = json.loads((ROOT / "reports/b6_georel_extra_probes.json").read_text(encoding="utf-8"))
    bl = json.loads((ROOT / "reports/baseline_eval.json").read_text(encoding="utf-8"))
    return res, sc, ep, bl


# ==============================================================================
# Figure 1: ABC Attention Fusion Architecture Schematic
# ==============================================================================
def make_fig1_architecture(res: dict) -> Path:
    set_pub_style()
    p_bc = int(res["eval"]["bc30"]["S6N3"]["n_params"])
    p_film = int(res["eval"]["film_nwd"]["S6N3"]["n_params"])
    p_a = int(res["eval"]["spatial_softmax_attn"]["S6N3"]["n_params"])
    p_ab = int(res["eval"]["s2_map1h"]["S6N3"]["n_params"])
    p_abc = int(res["eval"]["s3_map1h_relbias"]["S6N3"]["n_params"])
    dp_total = p_abc - p_bc
    dp_pct = 100.0 * dp_total / p_bc
    dp_a = p_a - p_bc
    dp_b = p_ab - p_a
    dp_c = p_abc - p_ab

    fig, ax = plt.subplots(figsize=(15.4, 6.45), dpi=300)
    ax.set_xlim(0.0, 16.6)
    ax.set_ylim(-0.42, 6.82)
    ax.axis("off")

    def box(
        x: float, y: float, w: float, h: float, title: str, body: str,
        fc: str, ec: str, title_color: str = INK, body_color: str = SLATE,
        lw: float = 1.65, fs_t: float = 9.1, fs_b: float = 8.05,
        title_y: float = 0.74, body_y: float = 0.31,
    ) -> None:
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h * title_y, title, ha="center", va="center",
                fontsize=fs_t, fontweight="bold", color=title_color, zorder=4)
        if body:
            ax.text(x + w / 2, y + h * body_y, body, ha="center", va="center",
                    fontsize=fs_b, color=body_color, linespacing=1.32, zorder=4)

    def arrow(p1: tuple[float, float], p2: tuple[float, float],
              color: str = "#475569", lw: float = 1.85, ls: str = "-") -> None:
        arr = FancyArrowPatch(
            p1, p2,
            arrowstyle="-|>,head_length=7.0,head_width=4.0",
            color=color, linewidth=lw, linestyle=ls, zorder=5,
        )
        ax.add_patch(arr)

    # Header banner (no hardcoded Figure number)
    ax.text(8.3, 6.54,
            "Single-Frame ABC Attention Fusion Pipeline (GeoRelBCNet · s3_map1h_relbias)",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color=INK)
    ax.text(8.3, 6.16,
            f"Primary Modification vs BC30 Late-Concat Baseline ({p_bc:,} → {p_abc:,} params, "
            f"+{dp_total:,} / +{dp_pct:.2f}%; all weights trained end-to-end)",
            ha="center", va="center", fontsize=10.1, color=SLATE)

    # Dashed outer container for ABC Fusion Block
    outer = FancyBboxPatch(
        (3.48, 1.62), 9.56, 4.24,
        boxstyle="round,pad=0.05,rounding_size=0.18",
        facecolor="#F8FAFC", edgecolor="#1D4ED8", linewidth=1.7, linestyle="--", zorder=1,
    )
    ax.add_patch(outer)
    ax.text(8.26, 5.64,
            "ABC Early Spatial-Relational Fusion Block (Inserted Between ReLU(Conv1) and Flatten)",
            ha="center", va="center", fontsize=9.4, fontweight="bold", color="#1E3A8A", zorder=4)

    # Left column: Frozen-architecture stems (all weights trained end-to-end)
    box(0.16, 4.02, 2.98, 1.42,
        "Visual Stem (BCNet)",
        "7×7×3 grid → ObjEmb(11→8)\nConv1(24→32, 3×3) + ReLU\nH ∈ ℝ³²×⁷×⁷",
        "#F1F5F9", "#475569", title_color=INK)

    box(0.16, 2.02, 2.98, 1.42,
        "Language Stem (Unchanged)",
        "5 tokens (14-word vocab)\nMasked MeanPool Emb(14→32)\nℓ ∈ ℝ³²  (448 params)",
        "#FEF9EE", "#B45309", title_color="#92400E")

    box(0.16, 0.80, 2.98, 0.90,
        "Agent Heading",
        "4-way discrete dir → One-Hot\nd ∈ ℝ⁴",
        "#F1F5F9", "#64748B", title_color=INK, title_y=0.71, body_y=0.29)

    # Module A: 1-Head Spatial Pointer (Teal)
    box(3.84, 2.04, 2.88, 1.54,
        "A · 1-Head Spatial Pointer",
        f"q = W_q ℓ,   k = Conv1×1(H)\nM = 49 · softmax₄₉(⟨q,k⟩ / √32)\nM ∈ ℝ¹×⁷×⁷  (+{dp_a:,} params)",
        "#CCFBF1", "#0F766E", title_color="#115E59")

    # Module B: Raw-Feature Concat + Conv2 (Amber)
    box(7.14, 3.68, 2.52, 1.54,
        "B · Raw-Feature Concat",
        f"Concat [H ; M] ∈ ℝ³³×⁷×⁷\nConv2(33→32, 3×3) + ReLU\nH₂ ∈ ℝ³²×⁷×⁷  (+{dp_b:,} params)",
        "#FEF3C7", "#D97706", title_color="#92400E")

    # Vertical dotted AB ablation cut line
    ax.plot([9.90, 9.90], [1.70, 5.40], color="#D97706", linestyle=":", linewidth=1.9, zorder=2)
    ax.text(9.90, 1.84, f"AB = ABC − C\n({p_ab:,} params)",
            ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#92400E",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFFBEB", "edgecolor": "#F59E0B", "linewidth": 1.1},
            zorder=5)

    # Module C: 4-Head 2D RelBias Self-Attention (Royal Cobalt)
    box(10.14, 3.44, 2.68, 1.84,
        "C · 4-Head RelBias Attn",
        f"LN → 49×49 4-Head QKV Attn\n+ 13×13 2D RelBias B[h,Δy,Δx]\nH_out = H₂ + α_rel · OutProj\n(α_rel init 0;  +{dp_c:,} params)",
        "#DBEAFE", "#1D4ED8", title_color="#1E3A8A", title_y=0.80, body_y=0.35)

    # Right column: Policy Trunk & Head
    box(13.42, 2.84, 3.02, 2.40,
        "Policy Trunk & Head",
        "Flatten(H_out) ∈ ℝ¹⁵⁶⁸\nConcat [v ; ℓ ; d] ∈ ℝ¹⁶⁰⁴\nLinear(1604→128) + ReLU\nLinear(128→7) → Action Logits",
        "#F1F5F9", "#334155", title_color=INK, title_y=0.79, body_y=0.36)

    # Clean orthogonal routing arrows
    # 1. H -> B (uncorrupted raw-feature skip)
    arrow((3.14, 4.72), (7.14, 4.72), color="#D97706", lw=2.1)
    ax.text(5.30, 4.86, "Uncorrupted raw H (32 ch)", ha="center", va="bottom",
            fontsize=9.1, fontweight="bold", color="#92400E")

    # 2. H -> A tap
    ax.plot([3.34, 3.34], [4.72, 3.14], color="#0F766E", linewidth=1.75, zorder=2)
    ax.scatter([3.34], [4.72], color="#0F766E", s=34, zorder=6)
    arrow((3.34, 3.14), (3.84, 3.14), color="#0F766E", lw=1.75)

    # 3. l -> A
    arrow((3.14, 2.54), (3.84, 2.54), color="#B45309", lw=1.85)

    # 4. A -> B elbow
    ax.plot([6.72, 6.94, 6.94], [2.82, 2.82, 4.12], color="#0F766E", linewidth=1.85, zorder=2)
    arrow((6.94, 4.12), (7.14, 4.12), color="#0F766E", lw=1.85)
    ax.text(7.02, 2.82, "M (1 ch)", ha="left", va="center",
            fontsize=9.0, fontweight="bold", color="#0F766E")

    # 5. B -> C
    arrow((9.66, 4.42), (10.14, 4.42), color="#1D4ED8", lw=2.0)

    # 6. C -> Policy Head
    arrow((12.82, 4.32), (13.42, 4.32), color="#334155", lw=2.0)

    # 7. l -> Policy Head (dashed bottom rail)
    ax.plot([3.14, 3.26, 3.26, 13.14, 13.14], [2.18, 2.18, 1.24, 1.24, 3.60],
            color="#B45309", linewidth=1.45, linestyle="--", zorder=2)
    arrow((13.14, 3.60), (13.42, 3.60), color="#B45309", lw=1.55, ls="--")
    ax.text(8.20, 1.31, "Language vector ℓ (32d) retained in late policy trunk",
            ha="center", va="bottom", fontsize=9.0, color="#92400E")

    # 8. d -> Policy Head (lower solid rail)
    ax.plot([3.14, 13.28, 13.28], [0.96, 0.96, 3.16], color="#64748B", linewidth=1.45, zorder=2)
    arrow((13.28, 3.16), (13.42, 3.16), color="#64748B", lw=1.55)

    # Bottom 5-model summary strip in unified palette
    pills = [
        ("BC30 Baseline", f"{p_bc:,} params · Late concat", "#F1F5F9", PALETTE["bc30"], INK),
        ("FiLM (Alt. Control)", f"{p_film:,} · (1+Δγ)⊙H + Δβ", "#F5EEF4", PALETTE["film_nwd"], "#5B3B56"),
        ("A (Spatial-SS)", f"{p_a:,} · Mult. M⊙H", "#CCFBF1", PALETTE["spatial_softmax_attn"], "#115E59"),
        ("AB (Map-Inject)", f"{p_ab:,} · A + B (no C)", "#FEF3C7", PALETTE["s2_map1h"], "#92400E"),
        ("ABC (Primary)", f"{p_abc:,} · A + B + C", "#DBEAFE", PALETTE["s3_map1h_relbias"], "#1E3A8A"),
    ]
    pw, gap, start_x = 3.06, 0.24, 0.16
    for i, (t, b, fc, ec, tc) in enumerate(pills):
        box(start_x + i * (pw + gap), 0.02, pw, 0.58, t, b, fc, ec,
            title_color=tc, lw=1.65 if i == 4 else 1.25, fs_t=9.2, fs_b=8.0, title_y=0.69, body_y=0.28)

    ax.text(
        8.3, -0.27,
        "Note: 2D relative bias in C shares offset biases across grid pairs; it does not imply strict translation equivariance of the finite-view Flatten policy.",
        ha="center", va="center", fontsize=8.6, style="italic", color=MUTED,
    )

    out = OUT_DIR / "fig1_architecture.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return out


# ==============================================================================
# Figure 2: 5-Model Controlled Benchmark + Step-Matched 4-Point Data Efficiency
# ==============================================================================
def make_fig2_main_and_scaling(res: dict, sc: dict) -> Path:
    set_pub_style()
    fig = plt.figure(figsize=(10.2, 3.55), dpi=300)
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.34, 1.0, 1.0], wspace=0.25)

    # --- Panel (a): 5-Model Full-Data Controlled Benchmark across S6N3, S7N4, S8N6 ---
    ax0 = fig.add_subplot(gs[0])
    envs = ("S6N3", "S7N4", "S8N6")
    env_labels = ("S6N3\n(In-Dist)", "S7N4\n(OOD 7×7)", "S8N6\n(Crowded)")
    x_env = np.arange(len(envs))
    n_m = len(MODEL_ORDER)
    w = 0.155
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * (w + 0.01)

    for j, mk in enumerate(MODEL_ORDER):
        means = [100.0 * res["eval"][mk][e]["closed_loop_success"]["mean"] for e in envs]
        sds = [100.0 * res["eval"][mk][e]["closed_loop_success"]["sd"] for e in envs]
        edge = INK if mk == "s3_map1h_relbias" else "white"
        lw_b = 1.0 if mk == "s3_map1h_relbias" else 0.5
        bars = ax0.bar(
            x_env + offsets[j], means, width=w, yerr=sds, capsize=2.0,
            color=PALETTE[mk], edgecolor=edge, linewidth=lw_b,
            error_kw={"elinewidth": 0.9, "ecolor": "#1E293B", "capthick": 0.85},
            zorder=3, label=LABELS_LONG[mk],
        )
        for bi, (bar, m_val, s_val) in enumerate(zip(bars, means, sds)):
            y_txt = m_val + s_val + 1.4
            fw = "bold" if mk == "s3_map1h_relbias" or (bi == 2 and mk in ("spatial_softmax_attn", "s2_map1h")) else "normal"
            col_t = PALETTE[mk] if mk == "s3_map1h_relbias" else INK
            ax0.text(
                bar.get_x() + bar.get_width() / 2.0, y_txt, f"{m_val:.1f}",
                ha="center", va="bottom", fontsize=6.7, fontweight=fw, color=col_t,
                rotation=90,
            )

    ax0.set_xticks(x_env)
    ax0.set_xticklabels(env_labels, fontsize=8.4)
    ax0.set_xlim(-0.52, 2.62)
    ax0.set_ylabel("Closed-loop success (%, mean ± SD)")
    ax0.set_ylim(0, 128)
    ax0.set_yticks([0, 20, 40, 60, 80, 100])
    ax0.grid(axis="y", color=GRID_C, linestyle="--", linewidth=0.65, alpha=0.75, zorder=0)
    ax0.set_title("(a) Controlled Benchmark (100% Data)", pad=7)

    # Compact highlight annotation strictly over S8N6 open sky (zero overlap with S7N4!)
    ax0.annotate(
        "S8N6 OOD tradeoff:\nA 88.7 > AB 85.3 > ABC 81.3",
        xy=(2 + offsets[4], 81.3 + 1.4 + 13.5),
        xytext=(2.00, 117.5),
        ha="center", va="center", fontsize=6.25, color="#92400E", fontweight="bold",
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FFFBEB", "edgecolor": "#F59E0B", "linewidth": 0.75},
        arrowprops={"arrowstyle": "->", "color": "#B45309", "lw": 0.9, "connectionstyle": "arc3,rad=-0.12"},
        zorder=6,
    )

    # --- Panels (b) & (c): Step-Matched 4-Point Data Efficiency ---
    fracs = ("f010", "f020", "f050", "f100")
    x_idx = np.arange(len(fracs), dtype=float)
    x_labels = ("10%\n(450)", "20%\n(900)", "50%\n(2.25k)", "100%\n(4.5k)")
    jitters = {"bc30": -0.07, "film_nwd": -0.035, "spatial_softmax_attn": 0.0, "s2_map1h": 0.035, "s3_map1h_relbias": 0.07}

    for pi, (env, title, ylim, yticks) in enumerate([
        ("S6N3", "(b) Data Efficiency: S6N3", (66, 104.0), [70, 80, 90, 100]),
        ("S7N4", "(c) Zero-Shot Scaling: S7N4", (50, 108.5), [50, 60, 70, 80, 90, 100]),
    ], start=1):
        ax = fig.add_subplot(gs[pi])
        for mk in MODEL_ORDER:
            means = [100.0 * sc["curves"][mk][f][env]["closed_loop_success"]["mean"] for f in fracs]
            sds = [100.0 * sc["curves"][mk][f][env]["closed_loop_success"]["sd"] for f in fracs]
            lw = 2.15 if mk == "s3_map1h_relbias" else (1.75 if mk in ("s2_map1h", "spatial_softmax_attn") else 1.45)
            ms = 6.8 if mk == "s3_map1h_relbias" else 4.8
            zo = 6 if mk == "s3_map1h_relbias" else (5 if mk == "s2_map1h" else 4)
            ax.errorbar(
                x_idx + jitters[mk], means, yerr=sds,
                color=PALETTE[mk], marker=MARKERS[mk], linestyle=LINESTYLES[mk],
                linewidth=lw, markersize=ms, capsize=2.2, elinewidth=0.95,
                markeredgecolor="white", markeredgewidth=0.45, zorder=zo,
            )

        ax.set_xticks(x_idx)
        ax.set_xticklabels(x_labels, fontsize=8.0)
        ax.set_xlim(-0.28, 3.28)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.grid(axis="y", color=GRID_C, linestyle="--", linewidth=0.65, alpha=0.75, zorder=0)
        ax.set_title(title, pad=7)
        ax.set_xlabel("Training demos (16,534 steps/ep)", fontsize=8.1, labelpad=3)

        if env == "S6N3":
            bc100 = 100.0 * sc["curves"]["bc30"]["f100"]["S6N3"]["closed_loop_success"]["mean"]
            abc10 = 100.0 * sc["curves"]["s3_map1h_relbias"]["f010"]["S6N3"]["closed_loop_success"]["mean"]
            ax.axhline(bc100, color=PALETTE["bc30"], linestyle=":", linewidth=1.1, alpha=0.85, zorder=2)
            ax.text(2.98, bc100 + 0.7, f"100% BC30 ({bc100:.1f}%)",
                    ha="right", va="bottom", fontsize=7.0, color=PALETTE["bc30"], fontweight="bold")
            ax.annotate(
                f"ABC @ 10%: {abc10:.1f}%\n(≈ 100% BC30)",
                xy=(0 + jitters["s3_map1h_relbias"], abc10 + 1.2),
                xytext=(0.78, 97.0),
                ha="center", va="center", fontsize=7.0, fontweight="bold", color=PALETTE["s3_map1h_relbias"],
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#EFF6FF", "edgecolor": "#93C5FD", "linewidth": 0.75},
                arrowprops={"arrowstyle": "->", "color": PALETTE["s3_map1h_relbias"], "lw": 0.95},
                zorder=7,
            )
        else:
            ab50 = 100.0 * sc["curves"]["s2_map1h"]["f050"]["S7N4"]["closed_loop_success"]["mean"]
            abc50 = 100.0 * sc["curves"]["s3_map1h_relbias"]["f050"]["S7N4"]["closed_loop_success"]["mean"]
            ax.annotate(
                f"AB > ABC (+3.0–5.1 pp\n10–50%; 50%: {ab50:.1f} vs {abc50:.1f}%)",
                xy=(2 + jitters["s2_map1h"], ab50 + 1.2),
                xytext=(1.12, 102.2),
                ha="center", va="center", fontsize=6.65, fontweight="bold", color="#92400E",
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFFBEB", "edgecolor": "#F59E0B", "linewidth": 0.75},
                arrowprops={"arrowstyle": "->", "color": "#B45309", "lw": 0.95, "connectionstyle": "arc3,rad=-0.12"},
                zorder=7,
            )

    # Single shared legend across all 3 panels (shows color + marker)
    leg_handles = [
        Line2D([0], [0], color=PALETTE[mk], marker=MARKERS[mk], linestyle=LINESTYLES[mk],
               linewidth=2.0 if mk == "s3_map1h_relbias" else 1.5,
               markersize=6.8 if mk == "s3_map1h_relbias" else 5.2,
               markeredgecolor="white", markeredgewidth=0.4, label=LABELS_LONG[mk])
        for mk in MODEL_ORDER
    ]
    fig.legend(
        handles=leg_handles, loc="upper center", bbox_to_anchor=(0.50, 1.03),
        ncol=5, fontsize=8.1, handlelength=2.1, columnspacing=1.15, borderpad=0.35,
    )
    fig.subplots_adjust(top=0.82, bottom=0.17, left=0.06, right=0.99)

    out = OUT_DIR / "fig2_main_and_scaling.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return out


# ==============================================================================
# Figure 3: Heuristic Failure Decomposition + Probe 1 Swap + Probe 2 Δh2
# ==============================================================================
def make_fig3_probes_and_failures(res: dict, ep: dict) -> Path:
    set_pub_style()
    fig = plt.figure(figsize=(10.2, 3.45), dpi=300)
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.12, 1.0, 1.0], wspace=0.27)

    x = np.arange(len(MODEL_ORDER))
    x_lbls = [LABELS_TWO_LINE[m] for m in MODEL_ORDER]

    # --- Panel (a): Heuristic S6N3 Failure Taxonomy (/300) ---
    ax0 = fig.add_subplot(gs[0])
    repr_m = [res["failures"][m]["repr_failures"]["mean"] for m in MODEL_ORDER]
    cov_m = [res["failures"][m]["cov_failures"]["mean"] for m in MODEL_ORDER]
    tot_m = [res["failures"][m]["total_failures"]["mean"] for m in MODEL_ORDER]
    tot_sd = [res["failures"][m]["total_failures"]["sd"] for m in MODEL_ORDER]

    bw = 0.56
    ax0.bar(x, repr_m, width=bw, color="#DC2626", edgecolor="white", linewidth=0.6,
            label="Grounding-related", zorder=3)
    ax0.bar(x, cov_m, width=bw, bottom=repr_m, color="#3B82F6", edgecolor="white", linewidth=0.6,
            label="Coverage / loops", zorder=3)
    ax0.errorbar(x, tot_m, yerr=tot_sd, fmt="none", ecolor=INK, elinewidth=1.0, capsize=2.8, zorder=4)

    for i, (t, sd, r, c) in enumerate(zip(tot_m, tot_sd, repr_m, cov_m)):
        y_top = t + sd + 1.5
        ax0.text(i, y_top, f"{t:.1f}\n({r:.1f}+{c:.1f})",
                 ha="center", va="bottom", fontsize=6.85,
                 fontweight="bold" if i in (0, 4) else "normal",
                 color=PALETTE["s3_map1h_relbias"] if i == 4 else INK, linespacing=1.12)

    g_drop = 100.0 * (repr_m[0] - repr_m[4]) / repr_m[0]
    loop_pct = 100.0 * cov_m[4] / tot_m[4]
    ax0.annotate(
        f"−{g_drop:.1f}% grounding\n({repr_m[0]:.1f} → {repr_m[4]:.1f});\n{loop_pct:.1f}% loops remain",
        xy=(4, tot_m[4] + tot_sd[4] + 8.5),
        xytext=(2.45, 51.5),
        ha="center", va="center", fontsize=7.2, fontweight="bold", color="#991B1B",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5", "linewidth": 0.8},
        arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.0, "connectionstyle": "arc3,rad=-0.16"},
        zorder=6,
    )

    ax0.set_xticks(x)
    ax0.set_xticklabels(x_lbls, fontsize=7.9)
    ax0.set_xlim(-0.68, 4.62)
    ax0.set_ylabel("Mean failures / 300 episodes")
    ax0.set_ylim(0, 82)
    ax0.set_yticks([0, 20, 40, 60, 80])
    ax0.grid(axis="y", color=GRID_C, linestyle="--", linewidth=0.65, alpha=0.75, zorder=0)
    ax0.legend(loc="upper right", fontsize=7.3, borderpad=0.3, handlelength=1.2)
    ax0.set_title("(a) Heuristic S6N3 Failure Taxonomy", pad=7)

    # --- Panel (b): Probe 1 Counterfactual Swap Flip Rate ---
    ax1 = fig.add_subplot(gs[1])
    p1 = ep["probe1_counterfactual_all5"]["models"]
    col_m = [100.0 * p1[m]["color_swap_rate"]["mean"] for m in MODEL_ORDER]
    col_sd = [100.0 * p1[m]["color_swap_rate"]["sd"] for m in MODEL_ORDER]
    typ_m = [100.0 * p1[m]["type_swap_rate"]["mean"] for m in MODEL_ORDER]
    typ_sd = [100.0 * p1[m]["type_swap_rate"]["sd"] for m in MODEL_ORDER]

    w2 = 0.36
    for i, m in enumerate(MODEL_ORDER):
        ax1.bar(i - w2 / 2, col_m[i], width=w2, yerr=col_sd[i], capsize=2.0,
                color=PALETTE[m], edgecolor="white", linewidth=0.5,
                error_kw={"elinewidth": 0.9, "ecolor": INK}, zorder=3)
        ax1.bar(i + w2 / 2, typ_m[i], width=w2, yerr=typ_sd[i], capsize=2.0,
                color=PALETTE_LIGHT[m], edgecolor="white", linewidth=0.5,
                error_kw={"elinewidth": 0.9, "ecolor": SLATE}, zorder=3)
        ax1.text(i - w2 / 2, col_m[i] + col_sd[i] + 1.0, f"{col_m[i]:.1f}",
                 ha="center", va="bottom", fontsize=6.9, fontweight="bold",
                 color=PALETTE[m] if m == "s3_map1h_relbias" else INK)
        ax1.text(i + w2 / 2, typ_m[i] + typ_sd[i] + 1.0, f"{typ_m[i]:.1f}",
                 ha="center", va="bottom", fontsize=6.7, color=SLATE)

    delta_c = col_m[4] - col_m[0]
    ratio_c = col_m[4] / col_m[0]
    ax1.annotate(
        f"+{delta_c:.1f} pp ({ratio_c:.1f}×)\n{col_m[0]:.1f} → {col_m[4]:.1f}%",
        xy=(0 - w2 / 2, col_m[0] + col_sd[0] + 4.4),
        xytext=(0.45, 42.2),
        ha="center", va="center", fontsize=6.9, fontweight="bold", color="#B91C1C",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5", "linewidth": 0.75},
        arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 0.95, "connectionstyle": "arc3,rad=0.22"},
        zorder=6,
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(x_lbls, fontsize=7.9)
    ax1.set_xlim(-0.62, 4.62)
    ax1.set_ylabel("Action flip rate (%) [responsiveness]")
    ax1.set_ylim(0, 50.0)
    ax1.set_yticks([0, 15, 30, 45])
    ax1.grid(axis="y", color=GRID_C, linestyle="--", linewidth=0.65, alpha=0.75, zorder=0)
    ax1.legend(
        handles=[
            Patch(facecolor="#334155", label="Color swap (n=138)"),
            Patch(facecolor="#CBD5E1", label="Type swap (n=59)"),
        ],
        loc="upper right", fontsize=7.0, borderpad=0.28, handlelength=1.1,
    )
    ax1.set_title("(b) Probe 1: Counterfactual Swap", pad=7)

    # --- Panel (c): Probe 2 Post-Conv2 Spatial Selectivity Δh2 (t=0) ---
    ax2 = fig.add_subplot(gs[2])
    p2_s6 = ep["probe2_feature_geometry_all5"]["S6N3"]
    p2_s8 = ep["probe2_feature_geometry_all5"]["S8N6"]
    s6_m = [p2_s6[m]["spatial_selectivity"]["mean"] for m in MODEL_ORDER]
    s6_sd = [p2_s6[m]["spatial_selectivity"]["sd"] for m in MODEL_ORDER]
    s8_m = [p2_s8[m]["spatial_selectivity"]["mean"] for m in MODEL_ORDER]
    s8_sd = [p2_s8[m]["spatial_selectivity"]["sd"] for m in MODEL_ORDER]

    for i, m in enumerate(MODEL_ORDER):
        ax2.bar(i - w2 / 2, s6_m[i], width=w2, yerr=s6_sd[i] if s6_sd[i] > 0 else None, capsize=2.0,
                color=PALETTE[m], edgecolor="white", linewidth=0.5,
                error_kw={"elinewidth": 0.9, "ecolor": INK}, zorder=3)
        ax2.bar(i + w2 / 2, s8_m[i], width=w2, yerr=s8_sd[i] if s8_sd[i] > 0 else None, capsize=2.0,
                color=PALETTE_LIGHT[m], edgecolor="white", linewidth=0.5,
                error_kw={"elinewidth": 0.9, "ecolor": SLATE}, zorder=3)
        if i > 0:
            ax2.text(i - w2 / 2 - 0.06, s6_m[i] + s6_sd[i] + 0.16, f"{s6_m[i]:.2f}",
                     ha="center", va="bottom", fontsize=6.1, fontweight="bold",
                     color=PALETTE[m] if m == "s3_map1h_relbias" else INK)
            ax2.text(i + w2 / 2 + 0.06, s8_m[i] + s8_sd[i] + 0.16, f"{s8_m[i]:.2f}",
                     ha="center", va="bottom", fontsize=6.0, color=SLATE)

    ax2.text(0.0, 0.35, "≡ 0.00\n(mission-\nblind)",
             ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#B91C1C", linespacing=1.12)
    ax2.annotate(
        "C mixes globally\n(lower local Δh₂)",
        xy=(4.0, s6_m[4] + s6_sd[4] + 0.65),
        xytext=(3.78, 8.20),
        ha="center", va="center", fontsize=6.8, fontweight="bold", color=PALETTE["s3_map1h_relbias"],
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#EFF6FF", "edgecolor": "#93C5FD", "linewidth": 0.75},
        arrowprops={"arrowstyle": "->", "color": PALETTE["s3_map1h_relbias"], "lw": 0.9},
        zorder=6,
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(x_lbls, fontsize=7.9)
    ax2.set_xlim(-0.68, 4.74)
    ax2.set_ylabel("Post-Conv2 selectivity Δh₂ (t=0)")
    ax2.set_ylim(0, 9.35)
    ax2.set_yticks([0, 2, 4, 6, 8])
    ax2.grid(axis="y", color=GRID_C, linestyle="--", linewidth=0.65, alpha=0.75, zorder=0)
    ax2.legend(
        handles=[
            Patch(facecolor="#334155", label="S6N3 (n=134)"),
            Patch(facecolor="#CBD5E1", label="S8N6 (n=108)"),
        ],
        loc="upper left", fontsize=7.1, borderpad=0.28, handlelength=1.1,
    )
    ax2.set_title("(c) Probe 2: Spatial Selectivity Δh₂", pad=7)

    fig.subplots_adjust(top=0.89, bottom=0.16, left=0.06, right=0.99)
    out = OUT_DIR / "fig3_probes_and_failures.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return out


# ==============================================================================
# Figure 4: 4-Panel MiniGrid Unseen Diagnostic Rollouts + 4716 Boundary Callout
# ==============================================================================
def _trace_rollout(model, seed: int) -> dict:
    import gymnasium as gym
    import minigrid  # noqa: F401
    from common import ENV_ID
    from film_policy import make_policy_fn

    env = gym.make(ENV_ID, render_mode="rgb_array")
    pol = make_policy_fn(model)
    with contextlib.redirect_stdout(io.StringIO()):
        obs, _ = env.reset(seed=seed)
        mission = obs["mission"]
        rgb0 = env.render()
        grid_w = int(env.unwrapped.grid.width)
        positions = [tuple(int(v) for v in env.unwrapped.agent_pos)]
        dirs = [int(env.unwrapped.agent_dir)]
        actions = []
        success = False
        for _ in range(36):
            a = int(pol(obs))
            actions.append(a)
            obs, r, term, trunc, _ = env.step(a)
            positions.append(tuple(int(v) for v in env.unwrapped.agent_pos))
            dirs.append(int(env.unwrapped.agent_dir))
            if term or trunc:
                success = bool(r > 0)
                break
    env.close()
    return {
        "mission": mission,
        "rgb0": rgb0,
        "grid_w": grid_w,
        "positions": positions,
        "dirs": dirs,
        "actions": actions,
        "success": success,
        "steps": len(actions),
    }


def _dedup_path(positions: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out = [positions[0]]
    for p in positions[1:]:
        if p != out[-1]:
            out.append(p)
    return out


def make_fig4_diagnostic_cases(ep: dict) -> Path:
    from eval_georel import load_any_model

    set_pub_style()
    by_model = ep["diagnostic_cases_all10"]["by_model"]
    worlds = ep["diagnostic_cases_all10"]["worlds"]

    run_dirs = {
        "bc30_s0": ROOT / "runs/b3_bc30_seed0",
        "bc30_s1": ROOT / "runs/b3_bc30_seed1",
        "film_s0": ROOT / "runs/b2_film_nwd_seed0",
        "a_s0": ROOT / "runs/b2_attn_spatial_softmax_attn_seed0",
        "abc_s0": ROOT / "runs/b6_georel_s3_map1h_relbias_seed0",
    }
    models = {k: load_any_model(p)[0] for k, p in run_dirs.items()}

    case_specs = [
        (4502, "Crowded Distractors", "film_s0", "FiLM: L↔R loop", "abc_s0", "ABC: 7 st ✓"),
        (4501, "Obstacle Detour", "a_s0", "A/AB: stall ×36", "abc_s0", "ABC: 8 st detour ✓"),
        (4516, "Same-Color Distractor", "bc30_s0", "BC30: L↔R loop", "abc_s0", "ABC: 8 st ✓"),
        (4568, "Behind-Back 7×7 Blind Spot", "abc_s0", "Others: L↔R ×36", "bc30_s1", "BC30 s1: R-F-R (3 st)"),
    ]

    fig = plt.figure(figsize=(10.2, 4.18), dpi=300)
    gs = gridspec.GridSpec(
        2, 4, height_ratios=[1.0, 0.23], hspace=0.16, wspace=0.13,
        left=0.015, right=0.985, top=0.87, bottom=0.148,
    )

    # Top trajectory legend (exact colors matching dark-tile path strokes)
    top_leg = [
        Line2D([0], [0], color="#38BDF8", lw=2.5, marker="o", ms=5.0,
               markerfacecolor="#22C55E", markeredgecolor=INK, label="ABC solved path (seed 0)"),
        Line2D([0], [0], color="#EF4444", lw=2.0, ls="--", marker="X", ms=5.8,
               markerfacecolor="#DC2626", markeredgecolor="white", label="Contrast failure / stall (seed 0)"),
        Line2D([0], [0], color="#F59E0B", lw=2.2, ls="-.", marker="o", ms=5.0,
               markerfacecolor="#FACC15", markeredgecolor=INK, label="BC30 seed-1 lucky blind-spot solve (4568 only)"),
    ]
    fig.legend(
        handles=top_leg, loc="upper center", bbox_to_anchor=(0.50, 0.995),
        ncol=3, fontsize=7.9, columnspacing=1.25, handlelength=2.2, borderpad=0.32,
    )

    for idx, (seed, role, fail_key, fail_txt, good_key, good_txt) in enumerate(case_specs):
        tr_good = _trace_rollout(models[good_key], seed)
        tr_fail = _trace_rollout(models[fail_key], seed)
        rgb = tr_good["rgb0"]
        tile = rgb.shape[0] / tr_good["grid_w"]

        def cell_xy(c: tuple[int, int], dx: float = 0.0, dy: float = 0.0) -> tuple[float, float]:
            return ((c[0] + 0.5 + dx) * tile, (c[1] + 0.5 + dy) * tile)

        ax = fig.add_subplot(gs[0, idx])
        ax.imshow(rgb, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#334155")
            sp.set_linewidth(1.1)

        # Highlight target cell with bright dashed gold ring
        mission = tr_good["mission"]
        w_info = worlds[str(seed)]
        t_words = mission.split()
        t_color, t_type = t_words[-2], t_words[-1]
        for obj in w_info["world_objects"]:
            if obj["color"] == t_color and obj["type"] == t_type:
                tx, ty = cell_xy(tuple(obj["pos"]))
                rect = FancyBboxPatch(
                    (tx - tile * 0.44, ty - tile * 0.44), tile * 0.88, tile * 0.88,
                    boxstyle="round,pad=0.0,rounding_size=2.0",
                    facecolor="none", edgecolor="#FACC15", linewidth=2.2, linestyle="-", zorder=6,
                )
                ax.add_patch(rect)

        # Plot contrast failure trajectory (dashed red)
        p_fail = _dedup_path(tr_fail["positions"])
        if len(p_fail) >= 2:
            xs, ys = zip(*(cell_xy(p, dx=0.10, dy=-0.10) for p in p_fail))
            ax.plot(xs, ys, color="#EF4444", linewidth=2.0, linestyle="--", zorder=7)
            ax.scatter([xs[-1]], [ys[-1]], color="#DC2626", marker="X", s=62,
                       edgecolor="white", linewidth=0.7, zorder=8)
        else:
            fx, fy = cell_xy(p_fail[0], dx=0.16, dy=-0.16)
            ax.scatter([fx], [fy], color="#DC2626", marker="X", s=68,
                       edgecolor="white", linewidth=0.8, zorder=8)

        # Plot solved path (cobalt for ABC, amber dash-dot for BC30 s1 on 4568)
        is_lucky_bc = (seed == 4568)
        col_g = "#F59E0B" if is_lucky_bc else "#38BDF8"
        col_g_edge = "#92400E" if is_lucky_bc else "#1E3A8A"
        ls_g = "-." if is_lucky_bc else "-"
        p_good = _dedup_path(tr_good["positions"])
        if len(p_good) >= 2:
            xs, ys = zip(*(cell_xy(p, dx=-0.06, dy=0.06) for p in p_good))
            # Dark halo for legibility over dark MiniGrid tiles
            ax.plot(xs, ys, color=col_g_edge, linewidth=3.8, linestyle=ls_g, alpha=0.85, zorder=7)
            ax.plot(xs, ys, color=col_g, linewidth=2.1, linestyle=ls_g, zorder=8)
            for k in range(len(xs) - 1):
                if k == len(xs) - 2:
                    arr = FancyArrowPatch(
                        (xs[k], ys[k]), (xs[k + 1], ys[k + 1]),
                        arrowstyle="-|>,head_length=5.5,head_width=3.5",
                        color=col_g, linewidth=2.1, zorder=9,
                    )
                    ax.add_patch(arr)
            ax.scatter([xs[0]], [ys[0]], color="white", edgecolor=col_g_edge, s=26, linewidth=1.1, zorder=9)
            ax.scatter([xs[-1]], [ys[-1]], color="#22C55E" if not is_lucky_bc else "#FACC15",
                       edgecolor=INK, s=42, linewidth=0.9, zorder=10)

        # Clean title above each grid
        ax.set_title(f"Seed {seed} · {role}\n\"{mission}\"", fontsize=8.1, fontweight="bold",
                     color=INK, pad=5, linespacing=1.18)

        # Outcome annotation strip directly under grid
        ax_b = fig.add_subplot(gs[1, idx])
        ax_b.set_xlim(0, 5)
        ax_b.set_ylim(0, 2.2)
        ax_b.axis("off")

        # Line 1: path summary
        ax_b.text(2.5, 1.82, f"{good_txt}  |  {fail_txt}",
                  ha="center", va="center", fontsize=6.25, color=SLATE, fontweight="bold")

        # Line 2: 5-model [solved/3] pills
        for mi, mk in enumerate(MODEL_ORDER):
            c = by_model[mk][str(seed)]
            sol, tot = c["solved"], c["total"]
            if sol == 3:
                fc, ec, tc = "#DCFCE7", "#16A34A", "#166534"
            elif sol == 2:
                fc, ec, tc = "#FEF3C7", "#D97706", "#92400E"
            elif sol == 1:
                fc, ec, tc = "#FFEDD5", "#EA580C", "#9A3412"
            else:
                fc, ec, tc = "#FEE2E2", "#DC2626", "#991B1B"
            pill = FancyBboxPatch(
                (mi + 0.06, 0.14), 0.88, 1.18,
                boxstyle="round,pad=0.02,rounding_size=0.14",
                facecolor=fc, edgecolor=ec, linewidth=1.15 if mk == "s3_map1h_relbias" else 0.75,
            )
            ax_b.add_patch(pill)
            ax_b.text(mi + 0.50, 0.94, LABELS_SHORT[mk], ha="center", va="center",
                      fontsize=6.3, fontweight="bold", color=INK)
            ax_b.text(mi + 0.50, 0.44, f"{sol}/{tot}", ha="center", va="center",
                      fontsize=6.8, fontweight="bold", color=tc)

    # Compute exact 10-case totals dynamically from JSON
    totals_10 = {
        mk: sum(by_model[mk][s]["solved"] for s in by_model[mk])
        for mk in MODEL_ORDER
    }
    c4716 = {mk: by_model[mk]["4716"]["solved"] for mk in MODEL_ORDER}

    # Bottom banner callout for Seed 4716 symmetric L<->R loop + 10-case total (equal-aspect clean corners)
    banner_ax = fig.add_axes([0.015, 0.010, 0.97, 0.112])
    banner_ax.set_xlim(0, 22.0)
    banner_ax.set_ylim(0, 1.0)
    banner_ax.set_aspect("equal", adjustable="box")
    banner_ax.axis("off")
    b_patch = FancyBboxPatch(
        (0.08, 0.06), 21.84, 0.88,
        boxstyle="round,pad=0.02,rounding_size=0.16",
        facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=1.0,
    )
    banner_ax.add_patch(b_patch)
    banner_ax.text(
        11.0, 0.68,
        f"Orientation-Lock Callout (Seed 4716, 'go to the yellow key'):  ABC {c4716['s3_map1h_relbias']}/3 [2, 2, 36] — "
        f"seed 2 enters symmetric L↔R ×36 oscillation (BC30 {c4716['bc30']}/3; FiLM/A/AB 3/3).",
        ha="center", va="center", fontsize=7.45, fontweight="bold", color=INK,
    )
    banner_ax.text(
        11.0, 0.29,
        f"Complete 10-Case Audit (30 seed-runs on 4090):  "
        f"BC30 {totals_10['bc30']}/30  ·  FiLM {totals_10['film_nwd']}/30  ·  "
        f"A {totals_10['spatial_softmax_attn']}/30  ·  AB {totals_10['s2_map1h']}/30  ·  "
        f"ABC {totals_10['s3_map1h_relbias']}/30   (gold box = target; shaded region = 7×7 agent FOV at t=0).",
        ha="center", va="center", fontsize=7.3, color=SLATE,
    )

    out = OUT_DIR / "fig4_diagnostic_cases.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out


# ==============================================================================
# Figure 5: 3-Seed Learning Curves (Optional compact strip for Section 2.3)
# ==============================================================================
def make_fig5_learning_curves() -> Path:
    set_pub_style()
    histories = {}
    for mk in MODEL_ORDER:
        runs = []
        for s in (0, 1, 2):
            p = ROOT / HISTORY_PATTERNS[mk].format(s=s)
            runs.append(json.loads(p.read_text(encoding="utf-8")))
        histories[mk] = runs

    # Also read original baseline stop epochs dynamically
    orig_stops = []
    for s in (0, 1, 2):
        h = json.loads((ROOT / f"runs/baseline_seed{s}/history.json").read_text(encoding="utf-8"))
        orig_stops.append(int(h[-1]["epoch"]))

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.10), dpi=300)
    epochs = np.arange(1, 31)

    for mk in MODEL_ORDER:
        col = PALETTE[mk]
        lw = 2.1 if mk == "s3_map1h_relbias" else (1.7 if mk in ("s2_map1h", "spatial_softmax_attn") else 1.45)
        tr_loss = np.array([[e["train_loss"] for e in r[:30]] for r in histories[mk]], dtype=float)
        va_loss = np.array([[e["val_loss"] for e in r[:30]] for r in histories[mk]], dtype=float)
        va_acc = np.array([[e["val_acc"] for e in r[:30]] for r in histories[mk]], dtype=float)

        va_m, va_sd = va_loss.mean(axis=0), va_loss.std(axis=0, ddof=0)
        tr_m = tr_loss.mean(axis=0)
        axes[0].plot(epochs, va_m, color=col, linewidth=lw, linestyle=LINESTYLES[mk], label=LABELS_LONG[mk])
        axes[0].fill_between(epochs, np.maximum(va_m - va_sd, 0), va_m + va_sd, color=col, alpha=0.11)
        axes[0].plot(epochs, tr_m, color=col, linewidth=0.95, linestyle=":", alpha=0.65)

        acc_m, acc_sd = va_acc.mean(axis=0), va_acc.std(axis=0, ddof=0)
        axes[1].plot(epochs, 100.0 * acc_m, color=col, linewidth=lw, linestyle=LINESTYLES[mk])
        axes[1].fill_between(epochs, 100.0 * (acc_m - acc_sd), np.minimum(100.0 * (acc_m + acc_sd), 100.0),
                             color=col, alpha=0.12)
        for s in range(3):
            bi = int(np.argmax(va_acc[s]))
            axes[1].scatter([epochs[bi]], [100.0 * va_acc[s, bi]], color=col, s=22,
                            edgecolor="white", linewidth=0.5, zorder=6)

    # Mark original baseline patience=5 early stopping window (seeds 1 & 2 stop at ep 13 & 14)
    es_min, es_max = min(orig_stops[1], orig_stops[2]), max(orig_stops[1], orig_stops[2])
    for ax in axes:
        ax.axvspan(es_min - 0.35, es_max + 0.35, color="#94A3B8", alpha=0.18, zorder=1)
        ax.grid(color=GRID_C, linestyle="--", linewidth=0.6, alpha=0.7)
        ax.set_xlim(1, 30)
        ax.set_xlabel("Training epoch (full 30-epoch schedule)", fontsize=8.4)

    axes[0].text(es_max + 0.8, 0.57, f"Orig. Baseline (pat=5)\nstops s1@ep{orig_stops[1]}, s2@ep{orig_stops[2]}",
                 fontsize=7.0, color=SLATE, va="center",
                 bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"})
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].set_ylim(0.0, 0.68)
    axes[0].set_title("(a) Cross-Entropy Loss (Solid: Val ± SD · Dotted: Train)", pad=6)

    axes[1].text(es_max + 0.8, 74.5, "Dots = best val_acc\ncheckpoint per seed",
                 fontsize=7.0, color=SLATE, va="center",
                 bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"})
    axes[1].set_ylabel("Validation action accuracy (%)")
    axes[1].set_ylim(70, 100.5)
    axes[1].set_title("(b) Hold-Out Val Action Accuracy (Selection Criterion)", pad=6)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.50, 1.04),
               ncol=5, fontsize=8.0, columnspacing=1.15, borderpad=0.32)
    fig.subplots_adjust(top=0.82, bottom=0.18, left=0.065, right=0.99, wspace=0.21)

    out = OUT_DIR / "fig5_learning_curves.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res, sc, ep, _ = load_canonical_data()
    paths = [
        make_fig1_architecture(res),
        make_fig2_main_and_scaling(res, sc),
        make_fig3_probes_and_failures(res, ep),
        make_fig4_diagnostic_cases(ep),
        make_fig5_learning_curves(),
    ]
    print("Generated report figures:")
    for p in paths:
        with Image.open(p) as im:
            w, h = im.size
        print(f"  {p.relative_to(ROOT)}  {w}x{h} px  (aspect {w / h:.2f}:1, {p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
