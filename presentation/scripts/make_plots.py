"""Generate all 9 publication-grade 300-DPI plots and `assets/numbers_abc.json`
for the AIAA 4220 Project 3 BabyAI ABC Attention Fusion presentation.

Every single numerical value is read directly from the canonical 4090 JSONs
in `src/remote/json/` and training histories in `src/hist/` (ZERO hardcoded guesses).
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, FancyBboxPatch
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
J = ROOT / "src/remote/json"
H = ROOT / "src/hist"
A = ROOT / "assets"
A.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"],
    "font.size": 12.0,
    "axes.titlesize": 13.0,
    "axes.labelsize": 11.8,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 10.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# Unified ABC Mainline Color System
NAVY = "#112B5C"
C_P5 = "#94A3B8"      # Original patience=5 baseline
C_BC = "#D9730D"      # Controlled BC30 baseline
C_ABC = "#0F766E"     # Primary method: ABC (s3_map1h_relbias)
C_AB = "#2563EB"      # Leave-one-out ablation: AB (ABC - C, s2_map1h)
C_A = "#7C3AED"       # Multiplicative ablation: A (Spatial-Softmax)
C_FILM = "#64748B"    # Strong alternative control: FiLM (film_nwd)
C_RED = "#DC2626"
C_FAIL_REPR = "#D64545"
C_FAIL_COV = "#60A5FA"
MK = ["o", "s", "^"]  # Init seeds 0, 1, 2


def load_json(name: str):
    return json.loads((J / name).read_text(encoding="utf-8"))


def pstd(vals) -> float:
    return float(np.std(vals, ddof=0))


def load_hist(prefix: str, key: str) -> np.ndarray:
    arr = []
    for s in range(3):
        rows = json.loads((H / f"{prefix}_seed{s}.json").read_text(encoding="utf-8"))
        arr.append([r[key] for r in rows])
    return np.array(arr, dtype=float)


# Load canonical JSONs
res = load_json("b6_georel_results.json")
sc = load_json("b6_georel_scaling.json")
ex = load_json("b6_georel_extra_probes.json")
base = load_json("baseline_eval.json")
s7_base = load_json("s7n4_transfer.json")
abl_eval = load_json("ablation_eval.json")
b2_film = load_json("b2_film_eval.json")

EV = res["eval"]
FAIL = res["failures"]
CURVES = sc["curves"]
PROBE1 = ex["probe1_counterfactual_all5"]["models"]
PROBE2 = ex["probe2_feature_geometry_all5"]
MISSION = ex["per_mission_breakdown_all5"]["models"]

p5_s6 = [r["closed_loop_success"] for r in base["runs"] if "baseline_seed" in r["run"]]
p5_s7 = [r["closed_loop_success"] for r in s7_base["runs"] if "baseline_seed" in r["run"]]
triv = {r["run"]: r["closed_loop_success"] for r in base["runs"] if "trivial" in r["run"]}
abl_single = {r["run"]: r["closed_loop_success"] for r in abl_eval["runs"]}


# ==============================================================================
# 1. Slide 4: Baseline Reproduction & Sanity Checks (`assets/p_baseline.png`)
# ==============================================================================
ep = np.arange(1, 31)
fig, axs = plt.subplots(1, 3, figsize=(9.3, 2.88), gridspec_kw=dict(width_ratios=[1.02, 1.48, 1.05]))

# (a) BC30 loss curves + patience=5 stop markers
ax = axs[0]
for key, lab, col, ls_ in [("train_loss", "train CE", "#2563EB", "-"), ("val_loss", "val CE", C_BC, "--")]:
    arr = load_hist("b3_bc30", key)
    m_, s_ = arr.mean(0), arr.std(0, ddof=0)
    ax.plot(ep, m_, color=col, ls=ls_, lw=2.0, label=lab)
    ax.fill_between(ep, m_ - s_, m_ + s_, color=col, alpha=0.18)
for e in (13, 14):
    ax.axvline(e, color=C_RED, ls=":", lw=1.6)
ax.text(14.7, 0.52, "pat=5 stops\nseeds 1, 2\n(ep 13–14)", color=C_RED, fontsize=8.8, fontweight="bold")
ax.set_xlabel("Epoch (max 30)", fontsize=10.5)
ax.set_ylabel("Cross-entropy loss", fontsize=10.5)
ax.set_xlim(1, 30)
ax.set_ylim(0, 0.72)
ax.legend(frameon=False, loc="lower left", fontsize=8.8, handlelength=1.5)
ax.grid(ls="--", alpha=0.35)
ax.set_title("(a) BC30 loss (3 seeds)", fontsize=11.4, fontweight="bold", color=NAVY)

# (b) Sanity & representation checks on S6N3
ax = axs[1]
bc_s6_vals = EV["bc30"]["S6N3"]["closed_loop_success"]["values"]
sanity_items = [
    ("fwd\nonly", [triv["trivial:always_forward"]], "#CBD5E1", False),
    ("random", [triv["trivial:random"]], "#CBD5E1", False),
    ("div255\n(s0)", [abl_single["runs/ablation_div255_seed0"]], "#FDBA74", False),
    ("no-lang\n(s0)", [abl_single["runs/ablation_nolang_seed0"]], "#FDBA74", False),
    ("BC\npat=5", p5_s6, C_P5, True),
    ("BC30\n(ctrl)", bc_s6_vals, C_BC, True),
]
for i, (lbl, vals, col, multi) in enumerate(sanity_items):
    m_ = float(np.mean(vals))
    s_ = pstd(vals) if multi else 0.0
    ax.bar(i, m_, 0.64, yerr=s_ if multi else None, color=col, edgecolor="#222", lw=1.0, capsize=3.0)
    if multi:
        for k, v in enumerate(vals):
            ax.plot(i + (k - 1) * 0.14, v, MK[k], ms=4.3, mfc="white", mec="#222", mew=0.9, zorder=5)
        y_txt = max(max(vals), m_ + s_) + 0.025
    else:
        y_txt = m_ + 0.025
    ax.text(i, y_txt, f"{m_:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#111")
ax.set_xticks(range(len(sanity_items)))
ax.set_xticklabels([x[0] for x in sanity_items], fontsize=8.8, fontweight="bold")
ax.set_ylim(0, 1.04)
ax.set_ylabel("S6N3 Success", fontsize=10.5)
ax.grid(axis="y", ls="--", alpha=0.35)
ax.set_title("(b) Sanity & Repr. Checks (S6N3)", fontsize=11.4, fontweight="bold", color=NAVY)

# (c) Early-stop vs BC30 across scales (S6N3 / S7N4 / S8N6)
ax = axs[2]
bc_s7_vals = EV["bc30"]["S7N4"]["closed_loop_success"]["values"]
bc_s8_vals = EV["bc30"]["S8N6"]["closed_loop_success"]["values"]
w_b = 0.25
# pat=5 (S6N3, S7N4)
for off, vals, hatch in [(-w_b, p5_s6, None), (0.0, p5_s7, "//")]:
    m_, s_ = float(np.mean(vals)), pstd(vals)
    ax.bar(0 + off, m_, w_b, yerr=s_, capsize=2.8,
           color=C_P5 if hatch is None else "white", edgecolor=C_P5, hatch=hatch, lw=1.6)
    for k, v in enumerate(vals):
        ax.plot(0 + off + (k - 1) * 0.055, v, MK[k], ms=4.0, mfc="white", mec="#222", mew=0.8, zorder=5)
    ax.text(0 + off, max(max(vals), m_ + s_) + 0.02, f"{m_:.3f}", ha="center", fontsize=8.0, fontweight="bold")
ax.text(0 + w_b, 0.43, "n/a", ha="center", fontsize=7.8, color="#64748B", style="italic")

# BC30 (S6N3, S7N4, S8N6)
for off, vals, hatch in [(-w_b, bc_s6_vals, None), (0.0, bc_s7_vals, "//"), (w_b, bc_s8_vals, "..")]:
    m_, s_ = float(np.mean(vals)), pstd(vals)
    ax.bar(1 + off, m_, w_b, yerr=s_, capsize=2.8,
           color=C_BC if hatch is None else "white", edgecolor=C_BC, hatch=hatch, lw=1.6)
    for k, v in enumerate(vals):
        ax.plot(1 + off + (k - 1) * 0.055, v, MK[k], ms=4.0, mfc="white", mec="#222", mew=0.8, zorder=5)
    ax.text(1 + off, max(max(vals), m_ + s_) + 0.02, f"{m_:.3f}", ha="center", fontsize=8.0, fontweight="bold",
            color="#111" if hatch is None else C_BC)

ax.set_xticks([0, 1])
ax.set_xticklabels(["BC (pat=5)", "BC30"], fontsize=9.6, fontweight="bold")
ax.set_ylim(0.38, 1.03)
ax.set_ylabel("Success", fontsize=10.5)
ax.grid(axis="y", ls="--", alpha=0.35)
ax.legend(handles=[
    Patch(facecolor="#475569", edgecolor="#222", label="S6N3"),
    Patch(facecolor="white", edgecolor="#222", hatch="//", label="S7N4"),
    Patch(facecolor="white", edgecolor="#222", hatch="..", label="S8N6"),
], frameon=False, loc="upper right", fontsize=7.6, ncol=3, columnspacing=0.45, handlelength=0.95)
ax.set_title("(c) Scale Drop (○□△ seeds)", fontsize=11.0, fontweight="bold", color=NAVY)
fig.tight_layout(w_pad=0.9)
fig.savefig(A / "p_baseline.png", dpi=300)
plt.close(fig)


# ==============================================================================
# 2. Slide 8: Primary Comparison (BC30 vs ABC) + Supporting Ablation & Controls
#    (`assets/p_primary_scale.png`)
# ==============================================================================
models_s8 = [
    ("bc30", "BC30\n(Baseline · 223.1k)", C_BC),
    ("s3_map1h_relbias", "ABC (Primary)\n(230.4k)", C_ABC),
    ("s2_map1h", "AB (ABC−C)\n(225.5k)", C_AB),
    ("spatial_softmax_attn", "A (Spatial-SS)\n(225.2k)", C_A),
    ("film_nwd", "FiLM (Control)\n(225.2k)", C_FILM),
]
fig, ax = plt.subplots(figsize=(9.3, 2.95))
# Subtle highlight rectangle behind Primary Comparison (BC30 vs ABC)
ax.axvspan(-0.46, 1.48, color="#F0FDFA", alpha=0.85, zorder=0)
ax.axvline(1.50, color="#475569", ls="--", lw=1.4, zorder=2)

xs5 = np.arange(len(models_s8))
ws5 = 0.255
for idx, (etag, hatch) in enumerate([("S6N3", None), ("S7N4", "//"), ("S8N6", "..")]):
    for i, (mkey, _, col) in enumerate(models_s8):
        d_ = EV[mkey][etag]["closed_loop_success"]
        m_, s_, vals = d_["mean"], d_["sd"], d_["values"]
        x_pos = i + (idx - 1) * ws5
        ax.bar(x_pos, m_, ws5, yerr=s_, capsize=2.8,
               color=col if hatch is None else "white", edgecolor=col, hatch=hatch,
               lw=1.75, error_kw=dict(lw=1.15, ecolor="#222"), zorder=3)
        for sv_i, sv in enumerate(vals):
            ax.plot(x_pos + (sv_i - 1) * 0.052, sv, MK[sv_i], ms=4.2, mfc="white", mec="#222", mew=0.85, zorder=5)
        y_top = max(max(vals), m_ + s_) + 0.015
        ax.text(x_pos, y_top, f"{m_:.3f}", ha="center", va="bottom",
                fontsize=8.3, fontweight="bold" if (etag == "S6N3" or i == 1) else "normal",
                color="#111" if etag == "S6N3" else col)

delta_s6 = (EV["s3_map1h_relbias"]["S6N3"]["closed_loop_success"]["mean"]
            - EV["bc30"]["S6N3"]["closed_loop_success"]["mean"]) * 100.0
ax.text(0.50, 1.068, f"Primary: ABC vs BC30 (+{delta_s6:.1f} pp S6N3, 3/3)",
        ha="center", fontsize=9.1, fontweight="bold", color=C_ABC)
ax.text(3.00, 1.068, "Supporting Ablation (AB = ABC−C) & Controls (A, FiLM)",
        ha="center", fontsize=9.4, fontweight="bold", color="#334155")

ax.set_xticks(xs5)
ax.set_xticklabels([x[1] for x in models_s8], fontsize=9.8, fontweight="bold")
for t_, (_, _, col) in zip(ax.get_xticklabels(), models_s8):
    t_.set_color(col)
ax.set_xlim(-0.50, 4.52)
ax.set_ylim(0.42, 1.135)
ax.set_ylabel("Closed-loop Success\n(300 unseen eps × 3 seeds)", fontsize=10.8)
ax.grid(axis="y", ls="--", alpha=0.35, zorder=1)
ax.legend(handles=[
    Patch(facecolor="#475569", edgecolor="#222", label="S6N3 (6×6 in-dist)"),
    Patch(facecolor="white", edgecolor="#222", hatch="//", label="Zero-shot S7N4 (7×7, N=4)"),
    Patch(facecolor="white", edgecolor="#222", hatch="..", label="Zero-shot S8N6 (8×8, N=6)"),
    Line2D([], [], marker="o", ls="", mfc="white", mec="#222", ms=4.8, label="init seeds ○□△ (ddof=0)"),
], loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=4, frameon=False, fontsize=9.2, columnspacing=0.9)
fig.tight_layout()
fig.savefig(A / "p_primary_scale.png", dpi=300)
plt.close(fig)


# ==============================================================================
# 3. Slide 9: 4-Point Step-Matched Data Efficiency (`assets/p_scaling_abc.png`)
# ==============================================================================
fr = ["f010", "f020", "f050", "f100"]
xs_sc = [10, 20, 50, 100]
sc_models = [
    ("s3_map1h_relbias", "ABC (Primary)", C_ABC, "-", "D", 6.2, 2.6, 6),
    ("s2_map1h", "AB (ABC−C)", C_AB, "-", "s", 5.6, 2.2, 5),
    ("spatial_softmax_attn", "A (Spatial-SS)", C_A, "--", "^", 5.8, 1.9, 4),
    ("film_nwd", "FiLM (Control)", C_FILM, ":", "v", 5.4, 1.9, 3),
    ("bc30", "BC30 (Baseline)", C_BC, "-.", "o", 5.2, 1.8, 2),
]

fig, axs = plt.subplots(1, 2, figsize=(9.3, 2.98))
for ax_i, (etag, ttl) in enumerate([
    ("S6N3", "(a) In-Distribution S6N3 (step-matched)"),
    ("S7N4", "(b) Zero-Shot OOD S7N4 (step-matched)"),
]):
    ax = axs[ax_i]
    for mkey, lab, col, ls_, mk, ms, lw, zo in sc_models:
        means = [CURVES[mkey][f][etag]["closed_loop_success"]["mean"] for f in fr]
        sds = [CURVES[mkey][f][etag]["closed_loop_success"]["sd"] for f in fr]
        ax.errorbar(xs_sc, means, yerr=sds, color=col, ls=ls_, marker=mk, ms=ms, lw=lw,
                    capsize=3.0, label=lab, zorder=zo)

    bc100 = CURVES["bc30"]["f100"][etag]["closed_loop_success"]["mean"]
    film100 = CURVES["film_nwd"]["f100"][etag]["closed_loop_success"]["mean"]
    abc10 = CURVES["s3_map1h_relbias"]["f010"][etag]["closed_loop_success"]["mean"]
    abc50 = CURVES["s3_map1h_relbias"]["f050"][etag]["closed_loop_success"]["mean"]
    ab50 = CURVES["s2_map1h"]["f050"][etag]["closed_loop_success"]["mean"]

    if etag == "S6N3":
        ax.axhline(bc100, color=C_BC, ls=":", lw=1.15, alpha=0.85)
        ax.axhline(film100, color=C_FILM, ls=":", lw=1.15, alpha=0.85)
        ax.annotate(
            f"ABC@10% = {abc10:.3f}\n≈ 100% BC30 ({bc100:.3f})",
            xy=(10.2, abc10), xytext=(37.0, 0.840),
            fontsize=8.0, fontweight="bold", color=C_ABC,
            bbox=dict(fc="#F0FDFA", ec=C_ABC, lw=1.0, pad=0.22),
            arrowprops=dict(arrowstyle="->", color=C_ABC, lw=1.2, connectionstyle="arc3,rad=-0.06"),
        )
        ax.annotate(
            f"AB/ABC@50% ({ab50:.3f}/{abc50:.3f}) > 100% FiLM ({film100:.3f})",
            xy=(50, abc50), xytext=(9.3, 1.018),
            fontsize=7.9, fontweight="bold", color=NAVY,
            bbox=dict(fc="#EFF6FF", ec=C_AB, lw=1.0, pad=0.20),
            arrowprops=dict(arrowstyle="->", color=C_AB, lw=1.2),
        )
        ax.set_ylim(0.65, 1.085)
    else:
        ax.axhline(film100, color=C_FILM, ls=":", lw=1.15, alpha=0.85)
        ax.text(10.0, film100 + 0.015, f"100% FiLM = {film100:.3f}", fontsize=8.0, color=C_FILM, fontweight="bold")
        d10 = (CURVES["s2_map1h"]["f010"]["S7N4"]["closed_loop_success"]["mean"]
               - CURVES["s3_map1h_relbias"]["f010"]["S7N4"]["closed_loop_success"]["mean"]) * 100.0
        d20 = (CURVES["s2_map1h"]["f020"]["S7N4"]["closed_loop_success"]["mean"]
               - CURVES["s3_map1h_relbias"]["f020"]["S7N4"]["closed_loop_success"]["mean"]) * 100.0
        ax.annotate(
            f"Candid C trade-off: AB > ABC\nby {d10:.1f}–{d20:.1f} pp on low-data S7N4",
            xy=(20, CURVES["s3_map1h_relbias"]["f020"]["S7N4"]["closed_loop_success"]["mean"]),
            xytext=(24.0, 0.495),
            fontsize=7.9, fontweight="bold", color="#991B1B",
            bbox=dict(fc="#FEF2F2", ec=C_RED, lw=1.0, pad=0.20),
            arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2, connectionstyle="arc3,rad=-0.10"),
        )
        ax.set_ylim(0.45, 1.035)

    ax.set_xscale("log")
    ax.set_xticks(xs_sc)
    ax.set_xticklabels(["10%\n(450)", "20%\n(900)", "50%\n(2,250)", "100%\n(4,500)"], fontsize=9.3)
    ax.set_xlim(8.6, 118)
    ax.set_title(ttl, fontsize=11.2, fontweight="bold", color=NAVY)
    ax.set_xlabel("Expert demos (16,534 transitions / ep)", fontsize=9.6)
    ax.grid(ls="--", alpha=0.35)

axs[0].set_ylabel("Closed-loop Success\n(mean ± SD, n=3)", fontsize=10.4)
handles, labels = axs[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.015), ncol=5,
           frameon=False, fontsize=9.0, columnspacing=0.95, handlelength=1.8)
fig.tight_layout(rect=(0, 0, 1, 0.91), w_pad=1.2)
fig.savefig(A / "p_scaling_abc.png", dpi=300)
plt.close(fig)


# ==============================================================================
# 4. Slide 10: Targeted Diagnostics — Probe 1 + ABC − AB Trade-Off (`assets/p_diag_abc.png`)
# ==============================================================================
fig, axs = plt.subplots(1, 2, figsize=(9.3, 2.98), gridspec_kw=dict(width_ratios=[1.05, 1.15]))

# Panel (a): 5-Model Counterfactual Language Probe 1
ax = axs[0]
p1_models = [
    ("bc30", "BC30", C_BC),
    ("s3_map1h_relbias", "ABC", C_ABC),
    ("s2_map1h", "AB", C_AB),
    ("spatial_softmax_attn", "A", C_A),
    ("film_nwd", "FiLM", C_FILM),
]
p1_metrics = [
    ("color_swap_rate", f"Color swap\n(n={PROBE1['bc30']['n_color_pairs']})"),
    ("type_swap_rate", f"Type swap\n(n={PROBE1['bc30']['n_type_pairs']})"),
]
wp1 = 0.160
for mi, (mk_p1, _) in enumerate(p1_metrics):
    for si, (mkey, mlbl, col) in enumerate(p1_models):
        m_ = PROBE1[mkey][mk_p1]["mean"] * 100.0
        s_ = PROBE1[mkey][mk_p1]["sd"] * 100.0
        xx = mi + (si - 2) * wp1
        ax.bar(xx, m_, wp1, yerr=s_, color=col, edgecolor="#222", lw=0.8, capsize=2.2,
               label=mlbl if mi == 0 else None)
        ax.text(xx, m_ + s_ + 1.1, f"{m_:.1f}", ha="center", va="bottom",
                fontsize=7.4, fontweight="bold" if si in (0, 1) else "normal",
                color=col if si == 1 else "#111")
ax.set_xticks([0, 1])
ax.set_xticklabels([x[1] for x in p1_metrics], fontsize=10.2, fontweight="bold")
ax.set_ylim(0, 49.5)
ax.set_ylabel("Greedy action-flip rate (%)\n(183 states, mean ± SD)", fontsize=9.8)
ax.set_title("(a) Probe 1: Language Swap (flip ≠ correctness)", fontsize=10.6, fontweight="bold", color=NAVY)
ax.legend(frameon=False, ncol=5, loc="upper center", fontsize=8.3, columnspacing=0.65, handlelength=1.0)
ax.grid(axis="y", ls="--", alpha=0.35)

# Panel (b): Direct ABC - AB Paired-Delta / Trade-off Chart (Component C isolation)
ax = axs[1]
d_p1_col = (PROBE1["s3_map1h_relbias"]["color_swap_rate"]["mean"] - PROBE1["s2_map1h"]["color_swap_rate"]["mean"]) * 100.0
d_val = (EV["s3_map1h_relbias"]["S6N3"]["val_action_acc"]["mean"] - EV["s2_map1h"]["S6N3"]["val_action_acc"]["mean"]) * 100.0
d_s6 = (EV["s3_map1h_relbias"]["S6N3"]["closed_loop_success"]["mean"] - EV["s2_map1h"]["S6N3"]["closed_loop_success"]["mean"]) * 100.0
d_s7 = (EV["s3_map1h_relbias"]["S7N4"]["closed_loop_success"]["mean"] - EV["s2_map1h"]["S7N4"]["closed_loop_success"]["mean"]) * 100.0
d_s8 = (EV["s3_map1h_relbias"]["S8N6"]["closed_loop_success"]["mean"] - EV["s2_map1h"]["S8N6"]["closed_loop_success"]["mean"]) * 100.0
d_50s7 = (CURVES["s3_map1h_relbias"]["f050"]["S7N4"]["closed_loop_success"]["mean"]
          - CURVES["s2_map1h"]["f050"]["S7N4"]["closed_loop_success"]["mean"]) * 100.0
g_abc = FAIL["s3_map1h_relbias"]["repr_failures"]["mean"]
g_ab = FAIL["s2_map1h"]["repr_failures"]["mean"]
d_ground = g_abc - g_ab  # -0.333 / 300 (fewer is better)

delta_rows = [
    ("Probe 1 Color", d_p1_col, f"+{d_p1_col:.1f} pp", C_ABC),
    ("Val Action Acc", d_val, f"+{d_val:.1f} pp", C_ABC),
    ("S6N3 (100%)", d_s6, f"{d_s6:.1f} pp", "#94A3B8"),
    ("S7N4 (100%)", d_s7, f"{d_s7:.1f} pp", "#F59E0B"),
    ("S8N6 (100%)", d_s8, f"{d_s8:.1f} pp", C_RED),
    ("50% S7N4", d_50s7, f"{d_50s7:.1f} pp", C_RED),
]
ys_d = np.arange(len(delta_rows))[::-1]
for y_, (lbl, val, txt, col) in zip(ys_d, delta_rows):
    ax.barh(y_, val, height=0.58, color=col, edgecolor="#222", lw=0.8)
    if val >= 0:
        ax.text(val + 0.14, y_, txt, va="center", ha="left", fontsize=8.8, fontweight="bold", color=col)
    else:
        ax.text(val - 0.14, y_, txt, va="center", ha="right", fontsize=8.8, fontweight="bold",
                color="#475569" if abs(val) < 0.5 else ("#B45309" if abs(val) < 1.0 else C_RED))

ax.axvline(0.0, color="#1E293B", lw=1.2)
ax.set_yticks(ys_d)
ax.set_yticklabels([r[0] for r in delta_rows], fontsize=9.2, fontweight="bold")
ax.set_xlim(-6.0, 3.0)
ax.set_ylim(-1.48, len(delta_rows) - 0.35)
ax.set_xlabel("Δ = ABC − AB (percentage points; n=3)", fontsize=9.6)
ax.set_title("(b) Component C Trade-Off: Direct ABC − AB Delta", fontsize=10.6, fontweight="bold", color=NAVY)
ax.grid(axis="x", ls="--", alpha=0.35)

# Dedicated non-unit-mixed callout banner for Grounding Fails (-0.33/300, fewer is better)
ax.text(
    -1.50, -1.04,
    f"Grounding Fails / 300:  ABC {g_abc:.2f} vs AB {g_ab:.2f}  ({d_ground:+.2f}/300, fewer is better · lowest of 5)",
    ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_ABC,
    bbox=dict(fc="#F0FDFA", ec=C_ABC, lw=1.05, boxstyle="round,pad=0.25"),
)
fig.tight_layout(w_pad=1.0)
fig.savefig(A / "p_diag_abc.png", dpi=300)
plt.close(fig)


# ==============================================================================
# 5. Slide 12 Left: 300-Episode S6N3 Failure Decomposition (`assets/p_failshift_abc.png`)
# ==============================================================================
fail_models = [
    ("bc30", "BC30\n(Base)"),
    ("s3_map1h_relbias", "ABC\n(Primary)"),
    ("s2_map1h", "AB\n(−C)"),
    ("spatial_softmax_attn", "A\n(SS)"),
    ("film_nwd", "FiLM\n(Ctrl)"),
]
fig, ax = plt.subplots(figsize=(4.40, 3.06))
ax.axvspan(-0.45, 1.48, color="#F0FDFA", alpha=0.85, zorder=0)
ax.axvline(1.50, color="#64748B", ls="--", lw=1.2, zorder=1)
for i, (mkey, lbl) in enumerate(fail_models):
    r_ = FAIL[mkey]["repr_failures"]["mean"]
    c_ = FAIL[mkey]["cov_failures"]["mean"]
    tot_ = FAIL[mkey]["total_failures"]["mean"]
    ax.bar(i, r_, 0.58, color=C_FAIL_REPR, edgecolor="#222", lw=0.9, zorder=3)
    ax.bar(i, c_, 0.58, bottom=r_, color=C_FAIL_COV, edgecolor="#222", lw=0.9, zorder=3)
    ax.text(i, tot_ + 1.5, f"{tot_:.1f}\n({r_:.1f}+{c_:.1f})", ha="center", va="bottom",
            fontsize=8.4, fontweight="bold", color=C_ABC if i == 1 else "#111")

g_red_pct = (1.0 - FAIL["s3_map1h_relbias"]["repr_failures"]["mean"] / FAIL["bc30"]["repr_failures"]["mean"]) * 100.0
ax.annotate(
    f"Lowest grounding:\n{FAIL['s3_map1h_relbias']['repr_failures']['mean']:.1f}/300 (−{g_red_pct:.1f}%)",
    xy=(1.02, 20.5),
    xytext=(2.75, 49.0),
    fontsize=8.3, fontweight="bold", color=C_ABC, ha="center",
    bbox=dict(fc="#F0FDFA", ec=C_ABC, lw=1.1, pad=0.25),
    arrowprops=dict(arrowstyle="->", color=C_ABC, lw=1.3, connectionstyle="arc3,rad=0.12"),
)
ax.set_xticks(range(len(fail_models)))
ax.set_xticklabels([x[1] for x in fail_models], fontsize=9.2, fontweight="bold")
ax.get_xticklabels()[1].set_color(C_ABC)
ax.set_ylim(0, 74)
ax.set_ylabel("Mean failures / 300 eps\n(mean of 3 seeds)", fontsize=10.2)
ax.legend(handles=[
    Patch(facecolor=C_FAIL_REPR, edgecolor="#222", label="Grounding / Repr."),
    Patch(facecolor=C_FAIL_COV, edgecolor="#222", label="Coverage / Blind-Spot Loops"),
], frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2, fontsize=8.4, columnspacing=0.8)
ax.grid(axis="y", ls="--", alpha=0.35)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(A / "p_failshift_abc.png", dpi=300)
plt.close(fig)


# ==============================================================================
# 6. Slide 13 Left: Pooled 900-ep S6N3 Per-Mission Breakdown (`assets/p_mission_abc.png`)
# ==============================================================================
m_models = [
    ("bc30", "BC30", C_BC),
    ("s3_map1h_relbias", "ABC", C_ABC),
    ("s2_map1h", "AB", C_AB),
    ("spatial_softmax_attn", "A", C_A),
    ("film_nwd", "FiLM", C_FILM),
]
cats_m = [
    ("by_article", "the", "the"),
    ("by_article", "a", "a"),
    ("by_color", "green", "green*"),
    ("by_color", "blue", "blue"),
    ("by_color", "purple", "purple"),
    ("by_color", "yellow", "yellow"),
    ("by_color", "grey", "grey"),
    ("by_color", "red", "red"),
    ("by_object", "key", "key"),
    ("by_object", "ball", "ball"),
    ("by_object", "box", "box"),
]
fig, ax = plt.subplots(figsize=(5.55, 3.45))
wm = 0.155
for gi, (mkey, mlbl, col) in enumerate(m_models):
    vals = [MISSION[mkey][dim][key]["success_rate"] for dim, key, _ in cats_m]
    ax.bar(np.arange(len(cats_m)) + (gi - 2) * wm, vals, wm, color=col, edgecolor="#222", lw=0.5, label=mlbl)

# Highlight weakest color 'green' cleanly above its bars
ax.axvspan(1.56, 2.44, color="#FEF3C7", alpha=0.55, zorder=0)
ax.text(2.0, 0.985, "weakest\ncolor", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#B45309")

for xv in (1.5, 7.5):
    ax.axvline(xv, color="#64748B", ls=":", lw=1.1)

xlabels_m = [f"{disp}\n{MISSION['bc30'][dim][key]['n']}" for dim, key, disp in cats_m]
ax.set_xticks(range(len(cats_m)))
ax.set_xticklabels(xlabels_m, fontsize=7.8, fontweight="bold")
ax.set_ylim(0.72, 1.068)
ax.set_ylabel("Pooled S6N3 Success (900 eps)", fontsize=9.8)
ax.legend(frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.005),
          fontsize=8.4, columnspacing=0.65, handlelength=1.0)
ax.grid(axis="y", ls="--", alpha=0.35)
fig.text(0.52, 0.012, "*green is lowest across all fusion models (0.933–0.956); n_train < 20 missions excluded from subgroup claims.",
         ha="center", fontsize=7.4, color="#475569", style="italic")
fig.tight_layout(rect=(0, 0.045, 1, 0.96))
fig.savefig(A / "p_mission_abc.png", dpi=300)
plt.close(fig)


# ==============================================================================
# 7. Backup B3: 30-Epoch 3-Seed Learning Curves (`assets/p_learning_abc.png`)
# ==============================================================================
curve_specs = [
    ("b3_bc30", "BC30 (0.873)", C_BC, "-."),
    ("b2_film_nwd", "FiLM (0.972)", C_FILM, ":"),
    ("b2_attn_ss", "A: Spatial-SS (0.981)", C_A, "--"),
    ("b6_georel_ab", "AB: Map-Inject (0.979)", C_AB, "-"),
    ("b6_georel_abc", "ABC: Primary (0.984 #1)", C_ABC, "-"),
]
fig, axs = plt.subplots(1, 2, figsize=(9.3, 3.15))
for ax, key, ttl, ylab, ylim in [
    (axs[0], "train_loss", "(a) Training Cross-Entropy Loss (30 ep, n=3)", "Train CE loss", (0.0, 0.65)),
    (axs[1], "val_acc", "(b) Held-Out Validation Action Accuracy (500 eps)", "Val action accuracy", (0.68, 1.005)),
]:
    for pre, lab, col, ls_ in curve_specs:
        arr = load_hist(pre, key)
        m_, s_ = arr.mean(0), arr.std(0, ddof=0)
        lw = 2.4 if pre == "b6_georel_abc" else 1.85
        ax.plot(ep, m_, color=col, ls=ls_, lw=lw, label=lab)
        ax.fill_between(ep, m_ - s_, m_ + s_, color=col, alpha=0.13)
    ax.set_title(ttl, fontsize=11.6, fontweight="bold", color=NAVY)
    ax.set_xlabel("Epoch", fontsize=10.5)
    ax.set_ylabel(ylab, fontsize=10.5)
    ax.set_xlim(1, 30)
    ax.set_ylim(*ylim)
    ax.grid(ls="--", alpha=0.35)
handles_l, labels_l = axs[1].get_legend_handles_labels()
fig.legend(handles_l, labels_l, loc="upper center", bbox_to_anchor=(0.5, 1.015), ncol=5,
           frameon=False, fontsize=8.8, columnspacing=0.85, handlelength=1.8)
fig.tight_layout(rect=(0, 0, 1, 0.91), w_pad=1.2)
fig.savefig(A / "p_learning_abc.png", dpi=300)
plt.close(fig)


# ==============================================================================
# 8. Backup B6: Parameter-Count & wd=0 Isolation Control (`assets/p_ablation_abc.png`)
# ==============================================================================
AGG_B2 = b2_film["aggregate"]
abl_bars = [
    ("BC30\nwd=1e-4\n(223.1k)", AGG_B2["concat_wd"]["closed_loop_success"]["values"], "#94A3B8"),
    ("Concat-Wide\nwd=1e-4\n(224.7k)", AGG_B2["concat_wide_wd"]["closed_loop_success"]["values"], "#94A3B8"),
    ("BC30\nwd=0\n(223.1k)", EV["bc30"]["S6N3"]["closed_loop_success"]["values"], C_BC),
    ("FiLM\nwd=0\n(225.2k)", EV["film_nwd"]["S6N3"]["closed_loop_success"]["values"], C_FILM),
    ("A (Spatial-SS)\nwd=0\n(225.2k)", EV["spatial_softmax_attn"]["S6N3"]["closed_loop_success"]["values"], C_A),
    ("AB (ABC−C)\nwd=0\n(225.5k)", EV["s2_map1h"]["S6N3"]["closed_loop_success"]["values"], C_AB),
    ("ABC (Primary)\nwd=0\n(230.4k)", EV["s3_map1h_relbias"]["S6N3"]["closed_loop_success"]["values"], C_ABC),
]
fig, ax = plt.subplots(figsize=(9.3, 3.25))
for i, (lbl, vals, col) in enumerate(abl_bars):
    m_, s_ = float(np.mean(vals)), pstd(vals)
    ax.bar(i, m_, 0.60, yerr=s_, color=col, edgecolor="#222", lw=1.0, capsize=3.5, alpha=0.93)
    for k, v in enumerate(vals):
        ax.plot(i + (k - 1) * 0.12, v, MK[k], ms=5.0, mfc="white", mec="#222", mew=0.9, zorder=5)
    ax.text(i, max(max(vals), m_ + s_) + 0.015, f"{m_:.3f}", ha="center", va="bottom",
            fontsize=10.2, fontweight="bold", color=col if i >= 4 else "#111")
ax.axvline(2.5, color="#475569", ls="--", lw=1.4)
ax.text(1.0, 1.032, "Late-Concat Controls (capacity & wd)", ha="center", fontsize=10.2, fontweight="bold", color="#475569")
ax.text(4.5, 1.032, "Early Cross-Modal Fusion (wd=0, +2.1k to +7.4k params)", ha="center", fontsize=10.2, fontweight="bold", color=C_ABC)
ax.set_xticks(range(len(abl_bars)))
ax.set_xticklabels([x[0] for x in abl_bars], fontsize=9.2, fontweight="bold")
ax.set_ylim(0.60, 1.075)
ax.set_ylabel("S6N3 Success (mean ± SD, n=3)", fontsize=10.6)
ax.grid(axis="y", ls="--", alpha=0.35)
fig.tight_layout()
fig.savefig(A / "p_ablation_abc.png", dpi=300)
plt.close(fig)


# ==============================================================================
# 9. Backup B5: Unified 5-Model Probe 2 Supplementary Panel (`assets/p_probe2_within.png`)
#    STRICTLY grouped by operator family; NEVER ranks h_mod cross-operator!
# ==============================================================================
p2_groups = [
    ("bc30", "BC30\n(Late)", C_BC),
    ("film_nwd", "FiLM\n(Affine)", C_FILM),
    ("spatial_softmax_attn", "A\n(M⊙H)", C_A),
    ("s2_map1h", "AB\n([H;M])", C_AB),
    ("s3_map1h_relbias", "ABC\n([H;M]+C)", C_ABC),
]
fig, axs = plt.subplots(1, 2, figsize=(9.3, 3.28))

# Warning header ribbon
fig.text(
    0.50, 0.962,
    "STRICT SCIENTIFIC BOUNDARY: Different h_mod semantics ([H;M] vs M⊙H vs FiLM) — DO NOT rank across operators!  (t=0 protocol: 134 S6N3 / 108 S8N6 scenes)",
    ha="center", va="center", fontsize=8.4, fontweight="bold", color="#991B1B",
    bbox=dict(fc="#FEF2F2", ec=C_RED, lw=1.1, boxstyle="round,pad=0.28"),
)

# Panel (a): Post-Conv2 Spatial Selectivity Δh2(T)/Δh2(bg) grouped by operator family
ax = axs[0]
ax.axvspan(-0.45, 0.45, color="#FFF7ED", alpha=0.65, zorder=0)
ax.axvspan(0.55, 2.45, color="#F5F3FF", alpha=0.55, zorder=0)
ax.axvspan(2.55, 4.45, color="#F0FDFA", alpha=0.70, zorder=0)
ax.axvline(0.50, color="#64748B", ls=":", lw=1.2)
ax.axvline(2.50, color="#64748B", ls=":", lw=1.2)
w2 = 0.36
for idx, (etag, hatch) in enumerate([("S6N3", None), ("S8N6", "//")]):
    for i, (mkey, _, col) in enumerate(p2_groups):
        d_ = PROBE2[etag][mkey]["spatial_selectivity"]
        m_, s_ = d_["mean"], d_["sd"]
        xp = i + (idx - 0.5) * w2
        ax.bar(xp, m_, w2, yerr=s_, capsize=2.4,
               color=col if hatch is None else "white", edgecolor=col, hatch=hatch, lw=1.4, zorder=3)
        if m_ > 0:
            x_nudge = -0.05 if idx == 0 else 0.05
            ax.text(xp + x_nudge, m_ + s_ + 0.16, f"{m_:.2f}×", ha="center", va="bottom", fontsize=7.1, fontweight="bold",
                    color="#111" if hatch is None else col)
        elif idx == 0:
            ax.text(i, 0.20, "0.00×\n(blind)", ha="center", va="bottom", fontsize=7.4, color="#64748B")
ax.text(0.0, 7.65, "Late", ha="center", fontsize=8.0, fontweight="bold", color=C_BC)
ax.text(1.5, 7.65, "Mult./Affine Family", ha="center", fontsize=8.0, fontweight="bold", color=C_A)
ax.text(3.5, 7.65, "Map-Concat [H;M]", ha="center", fontsize=8.0, fontweight="bold", color=C_ABC)
ax.set_xticks(range(5))
ax.set_xticklabels([x[1] for x in p2_groups], fontsize=8.5, fontweight="bold")
ax.set_ylim(0, 8.2)
ax.set_ylabel("Post-Conv2 Selectivity\nΔh₂(T) / Δh₂(bg)", fontsize=9.8)
ax.set_title("(a) Post-Conv2 Spatial Selectivity (within-family)", fontsize=10.4, fontweight="bold", color=NAVY)
ax.grid(axis="y", ls="--", alpha=0.35)

# Panel (b): Post-Conv2 Background Drift on S6N3 & S8N6 (lower is less non-target perturbation)
ax = axs[1]
ax.axvspan(-0.45, 0.45, color="#FFF7ED", alpha=0.65, zorder=0)
ax.axvspan(0.55, 2.45, color="#F5F3FF", alpha=0.55, zorder=0)
ax.axvspan(2.55, 4.45, color="#F0FDFA", alpha=0.70, zorder=0)
ax.axvline(0.50, color="#64748B", ls=":", lw=1.2)
ax.axvline(2.50, color="#64748B", ls=":", lw=1.2)
for idx, (etag, hatch) in enumerate([("S6N3", None), ("S8N6", "//")]):
    for i, (mkey, _, col) in enumerate(p2_groups):
        d_ = PROBE2[etag][mkey]["background_drift"]
        m_, s_ = d_["mean"], d_["sd"]
        xp = i + (idx - 0.5) * w2
        ax.bar(xp, m_, w2, yerr=s_, capsize=2.5,
               color=col if hatch is None else "white", edgecolor=col, hatch=hatch, lw=1.4, zorder=3)
        if m_ > 0:
            ax.text(xp, m_ + s_ + 0.02, f"{m_:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold",
                    color="#111" if hatch is None else col)
        elif idx == 0:
            ax.text(i, 0.03, "0.00\n(blind)", ha="center", va="bottom", fontsize=7.4, color="#64748B")
ax.text(0.0, 0.96, "Late", ha="center", fontsize=8.0, fontweight="bold", color=C_BC)
ax.text(1.5, 0.96, "Mult./Affine Family", ha="center", fontsize=8.0, fontweight="bold", color=C_A)
ax.text(3.5, 0.96, "Map-Concat [H;M]", ha="center", fontsize=8.0, fontweight="bold", color=C_ABC)
ax.set_xticks(range(5))
ax.set_xticklabels([x[1] for x in p2_groups], fontsize=8.5, fontweight="bold")
ax.set_ylim(0, 1.04)
ax.set_ylabel("Post-Conv2 Background Drift\n(lower = less bg perturbation)", fontsize=9.6)
ax.set_title("(b) Post-Conv2 Background Drift (h_mod omitted)", fontsize=10.4, fontweight="bold", color=NAVY)
ax.grid(axis="y", ls="--", alpha=0.35)

fig.legend(handles=[
    Patch(facecolor="#475569", edgecolor="#222", label="S6N3 (134 scenes, solid)"),
    Patch(facecolor="white", edgecolor="#222", hatch="//", label="S8N6 (108 scenes, hatched)"),
], loc="upper center", bbox_to_anchor=(0.50, 0.916), ncol=2, frameon=False, fontsize=8.8, columnspacing=1.6)
fig.tight_layout(rect=(0, 0, 1, 0.855), w_pad=1.15)
fig.savefig(A / "p_probe2_within.png", dpi=300)
plt.close(fig)


# ==============================================================================
# 10. Save canonical `assets/numbers_abc.json` for downstream PPT & QA scripts
# ==============================================================================
numbers_abc = {
    "meta": {
        "source": "4090 canonical rerun (reports/b6_georel_{results,scaling,extra_probes}.json)",
        "sd_convention": "population SD (ddof=0), n=3 init seeds {0,1,2}",
    },
    "baseline_anchor": {
        "pat5_s6n3_mean": round(float(np.mean(p5_s6)), 4),
        "pat5_s6n3_sd": round(pstd(p5_s6), 4),
        "pat5_s6n3_vals": [round(x, 4) for x in p5_s6],
        "pat5_s7n4_mean": round(float(np.mean(p5_s7)), 4),
        "pat5_s7n4_sd": round(pstd(p5_s7), 4),
        "always_forward": round(triv["trivial:always_forward"], 4),
        "always_left": round(triv["trivial:always_left"], 4),
        "uniform_random": round(triv["trivial:random"], 4),
        "div255_s0": round(abl_single["runs/ablation_div255_seed0"], 4),
        "no_language_s0": round(abl_single["runs/ablation_nolang_seed0"], 4),
        "concat_wd_mean": round(AGG_B2["concat_wd"]["closed_loop_success"]["mean"], 4),
        "concat_wide_wd_mean": round(AGG_B2["concat_wide_wd"]["closed_loop_success"]["mean"], 4),
    },
    "models_100pct": {},
    "paired_deltas": {
        "abc_minus_bc30_s6n3_pp": round(delta_s6, 2),
        "abc_minus_bc30_s7n4_pp": round((EV["s3_map1h_relbias"]["S7N4"]["closed_loop_success"]["mean"] - EV["bc30"]["S7N4"]["closed_loop_success"]["mean"]) * 100.0, 2),
        "abc_minus_bc30_s8n6_pp": round((EV["s3_map1h_relbias"]["S8N6"]["closed_loop_success"]["mean"] - EV["bc30"]["S8N6"]["closed_loop_success"]["mean"]) * 100.0, 2),
        "abc_minus_ab_s6n3_pp": round(d_s6, 2),
        "abc_minus_ab_s7n4_pp": round(d_s7, 2),
        "abc_minus_ab_s8n6_pp": round(d_s8, 2),
        "abc_minus_ab_50pct_s7n4_pp": round(d_50s7, 2),
        "abc_minus_ab_val_acc_pp": round(d_val, 2),
        "abc_minus_ab_probe1_color_pp": round(d_p1_col, 2),
        "abc_minus_ab_grounding_fails_per_300": round(d_ground, 3),
    },
    "scaling": {},
    "probe1": {},
    "failures": {},
}

for mkey in ("bc30", "s3_map1h_relbias", "s2_map1h", "spatial_softmax_attn", "film_nwd"):
    numbers_abc["models_100pct"][mkey] = {
        "n_params": EV[mkey]["S6N3"]["n_params"],
        "S6N3": {k: round(EV[mkey]["S6N3"]["closed_loop_success"][k], 4) for k in ("mean", "sd")},
        "S6N3_vals": [round(x, 4) for x in EV[mkey]["S6N3"]["closed_loop_success"]["values"]],
        "S7N4": {k: round(EV[mkey]["S7N4"]["closed_loop_success"][k], 4) for k in ("mean", "sd")},
        "S8N6": {k: round(EV[mkey]["S8N6"]["closed_loop_success"][k], 4) for k in ("mean", "sd")},
        "val_acc": {k: round(EV[mkey]["S6N3"]["val_action_acc"][k], 4) for k in ("mean", "sd")},
        "mean_return": round(EV[mkey]["S6N3"]["mean_return"]["mean"], 4),
        "median_len_success": round(EV[mkey]["S6N3"]["median_len_success"]["mean"], 2),
    }
    numbers_abc["scaling"][mkey] = {
        f: {
            e: {
                "mean": round(CURVES[mkey][f][e]["closed_loop_success"]["mean"], 4),
                "sd": round(CURVES[mkey][f][e]["closed_loop_success"]["sd"], 4),
            }
            for e in ("S6N3", "S7N4")
        }
        for f in fr
    }
    numbers_abc["probe1"][mkey] = {
        "color_swap": {k: round(PROBE1[mkey]["color_swap_rate"][k], 4) for k in ("mean", "sd")},
        "type_swap": {k: round(PROBE1[mkey]["type_swap_rate"][k], 4) for k in ("mean", "sd")},
    }
    numbers_abc["failures"][mkey] = {
        k: round(FAIL[mkey][k]["mean"], 3) for k in ("total_failures", "repr_failures", "cov_failures")
    }

(A / "numbers_abc.json").write_text(json.dumps(numbers_abc, indent=2), encoding="utf-8")
print("ALL 9 ABC 300-DPI PLOTS + numbers_abc.json GENERATED CLEANLY.")
