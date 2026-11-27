"""Render the focused ABC study summary and 300-DPI figures from saved JSONs; no simulator required."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from study import CASE_SEEDS, MODELS, NEW_VARIANTS, PRIMARY, RESULT_PATH, ROOT, assemble_results, validate_results

SCALING_PATH = ROOT / "reports/b6_georel_scaling.json"
EXTRA_PROBES_PATH = ROOT / "reports/b6_georel_extra_probes.json"
BASELINE_EVAL_PATH = ROOT / "reports/baseline_eval.json"
BASELINE_S7N4_PATH = ROOT / "reports/s7n4_transfer.json"
ABLATION_EVAL_PATH = ROOT / "reports/ablation_eval.json"

ALL10_SEEDS = (4501, 4502, 4516, 4560, 4565, 4568, 4570, 4582, 4630, 4716)

PALETTE = {
    "bc30": "#64748B",
    "film_nwd": "#D97706",
    "spatial_softmax_attn": "#0D9488",
    "s2_map1h": "#2563EB",
    "s3_map1h_relbias": "#7C3AED",
}

SHORT_LABELS = {
    "bc30": "BC30",
    "film_nwd": "FiLM",
    "spatial_softmax_attn": "A (Spatial-SS)",
    "s2_map1h": "AB (Map-Inject)",
    "s3_map1h_relbias": "ABC (Primary)",
}

PLOT_ORDER = ("bc30", "film_nwd", "spatial_softmax_attn", "s2_map1h", "s3_map1h_relbias")

HISTORY_PATTERNS = {
    "bc30": "runs/b3_bc30_seed{s}/history.json",
    "film_nwd": "runs/b2_film_nwd_seed{s}/history.json",
    "spatial_softmax_attn": "runs/b2_attn_spatial_softmax_attn_seed{s}/history.json",
    "s2_map1h": "runs/b6_georel_s2_map1h_seed{s}/history.json",
    "s3_map1h_relbias": "runs/b6_georel_s3_map1h_relbias_seed{s}/history.json",
}


def fmt(metric: dict) -> str:
    return f"{metric['mean']:.3f} ± {metric['sd']:.3f}"


def fmt_pp(delta: float) -> str:
    return f"{100.0 * delta:+.2f} pp"


def load_optional(path: Path) -> dict | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _baseline_patience5_stats() -> dict | None:
    b = load_optional(BASELINE_EVAL_PATH)
    s7 = load_optional(BASELINE_S7N4_PATH)
    if not b or not s7:
        return None
    runs = b["runs"][:3]
    s7_runs = s7["runs"][:3]

    def agg(vals: list[float]) -> dict:
        return {"mean": statistics.mean(vals), "sd": statistics.pstdev(vals), "values": vals}

    return {
        "S6N3_succ": agg([r["closed_loop_success"] for r in runs]),
        "S6N3_ret": agg([r["mean_return"] for r in runs]),
        "S6N3_med": agg([r["median_len_success"] for r in runs]),
        "val_acc": agg([r["val_action_acc"] for r in runs]),
        "S7N4_succ": agg([r["closed_loop_success"] for r in s7_runs]),
        "always_forward_succ": b["runs"][3]["closed_loop_success"],
        "always_left_succ": b["runs"][4]["closed_loop_success"],
        "uniform_random_succ": b["runs"][5]["closed_loop_success"],
        "uniform_random_med": b["runs"][5]["median_len_success"],
    }


def _render_markdown(res: dict, out_dir: Path) -> Path:
    scaling = load_optional(SCALING_PATH)
    extra = load_optional(EXTRA_PROBES_PATH)
    base_p5 = _baseline_patience5_stats()
    abl = load_optional(ABLATION_EVAL_PATH)

    labels = {k: label for k, label, _ in MODELS}
    c_deltas = ", ".join(
        f"{env} {fmt_pp(res['eval']['s3_map1h_relbias'][env]['closed_loop_success']['mean'] - res['eval']['s2_map1h'][env]['closed_loop_success']['mean'])}"
        for env in ("S6N3", "S7N4", "S8N6")
    )

    bc_vals = res["eval"]["bc30"]["S6N3"]["closed_loop_success"]["values"]
    abc_vals = res["eval"]["s3_map1h_relbias"]["S6N3"]["closed_loop_success"]["values"]
    paired_deltas = [a - b for a, b in zip(abc_vals, bc_vals)]
    paired_mean = statistics.mean(paired_deltas)
    paired_sd = statistics.pstdev(paired_deltas)
    n_pos = sum(1 for d in paired_deltas if d > 0)

    lines = [
        "# ABC Attention Fusion — Focused Summary & 5-Model Controlled Benchmark",
        "",
        "**Primary modification:** single-frame language-conditioned spatial fusion (**ABC**, `s3_map1h_relbias`, 230,436 params): **A** 1-head spatial pointer map `M = 49·softmax_49(⟨W_q ℓ, W_k H⟩/√C)`, **B** raw-feature/map concatenation `[H; M] → Conv2(33→32)`, and **C** 4-head 2D relative-bias `49×49` self-attention with zero-initialized `rel_scale`. All weights are trained end-to-end (not frozen).",
        "**Primary comparison:** `BC30` vs `ABC` (`s3_map1h_relbias`). `AB` (`s2_map1h`, removing C), `A` (`spatial_softmax_attn`, multiplicative fusion), and `FiLM` (`film_nwd`, alternative channel conditioning) are supporting controls.",
        "",
        "**Protocol & Disclosed Deviations (Handbook §5):** 4,500 training (`[0:4000] ∪ [4800:5300]`, disjoint supplement keeping total expert trajectories at exactly 5,000) + 500 validation (`[4000:4500]`) `BabyAIBot` expert episodes (`data/expert_5000.pkl`); Adam `lr=1e-3`, `wd=0`; 3 initialization seeds `{0, 1, 2}`; 300 unseen episodes per environment (`S6N3`: `4500:4800`, `S7N4`/`S8N6`: `10000:10300`); single-threaded CPU (`OMP_NUM_THREADS=1`). All metrics report `mean ± population SD (ddof=0)`. Disclosed deviations: (1) full 30 epochs without `patience=5` early stopping, checkpoint selected strictly by `val_action_acc` (original early-stopped baseline shown below for transparency); (2) `S6N3` test seeds `4500:4800` were observed during earlier branch exploration, so no untouched confirmatory test set is claimed.",
        "",
    ]

    if base_p5:
        abl_note = ""
        if abl and len(abl.get("runs", [])) >= 2:
            abl_note = (
                f" Single-seed (`seed 0`, vs `baseline_seed0` `0.877`) representation checks: "
                f"`div255` = `{abl['runs'][0]['closed_loop_success']:.3f}` (val `{abl['runs'][0]['val_action_acc']:.3f}`), "
                f"`no_language` = `{abl['runs'][1]['closed_loop_success']:.3f}` (val `{abl['runs'][1]['val_action_acc']:.3f}`)."
            )
        lines += [
            f"**Baseline sanity checks (`reports/baseline_eval.json`):** `always_forward` achieves `56.4%` training action share yet only **`{base_p5['always_forward_succ']:.3f}`** closed-loop `S6N3` success (`always_left`: `{base_p5['always_left_succ']:.3f}`; `uniform_random`: `{base_p5['uniform_random_succ']:.3f}`, median length `{base_p5['uniform_random_med']:.1f}`).{abl_note}",
            "",
        ]

    lines += [
        "## 1. Primary Comparison (`BC30` vs `ABC`) & Original Baseline Anchor",
        "",
        "| Method | Params | S6N3 success | Mean return | Median successful length (steps) | Val action accuracy | S7N4 success | S8N6 success |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if base_p5:
        lines.append(
            f"| Original Baseline (`patience=5`, frozen) | 223,071 | {fmt(base_p5['S6N3_succ'])} | {fmt(base_p5['S6N3_ret'])} | {fmt(base_p5['S6N3_med'])} | {fmt(base_p5['val_acc'])} | {fmt(base_p5['S7N4_succ'])} | — |"
        )
    for key in PRIMARY:
        e = res["eval"][key]
        s = e["S6N3"]
        success = fmt(s["closed_loop_success"])
        if key == PRIMARY[1]:
            success = f"**{success}**"
        lines.append(
            f"| {labels[key]} | {s['n_params']:,} | {success} | {fmt(s['mean_return'])} | {fmt(s['median_len_success'])} | {fmt(s['val_action_acc'])} | {fmt(e['S7N4']['closed_loop_success'])} | {fmt(e['S8N6']['closed_loop_success'])} |"
        )

    lines += [
        "",
        "| Method | Seed 0 S6N3 | Seed 1 S6N3 | Seed 2 S6N3 | Paired Δ vs BC30 (`mean ± SD`) |",
        "|---|---:|---:|---:|---:|",
    ]
    if base_p5:
        vals = base_p5["S6N3_succ"]["values"]
        lines.append("| Original Baseline (`patience=5`) | " + " | ".join(f"{v:.3f}" for v in vals) + " | early-stop reference |")
    for key in PRIMARY:
        vals = res["eval"][key]["S6N3"]["closed_loop_success"]["values"]
        delta_col = "—" if key == PRIMARY[0] else f"**{paired_mean:+.3f} ± {paired_sd:.3f}** ({n_pos}/3 positive)"
        lines.append(f"| {labels[key]} | " + " | ".join(f"{v:.3f}" for v in vals) + f" | {delta_col} |")

    lines += [
        "",
        "## 2. Component Ablations, Alternative Fusion & 4-Point Data Efficiency (`10%–100%`)",
        "",
        "A applies multiplicative weighting (`M ⊙ H`). AB replaces it with raw-feature/map concatenation `[H; M] → Conv2`; ABC adds 4-head 2D relative-bias self-attention (C) after `Conv2`. **AB vs ABC isolates C.**",
        "",
        "### 2.1 Full-Data 5-Model Controlled Benchmark (`100%` = 4,500 train episodes)",
        "",
        "| Method | Role | Params | S6N3 success | Mean return | Median len | Val action acc | S7N4 success | S8N6 success |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label, role in MODELS:
        e = res["eval"][key]
        s = e["S6N3"]
        lines.append(
            f"| {label} | {role} | {s['n_params']:,} | {fmt(s['closed_loop_success'])} | {fmt(s['mean_return'])} | {fmt(s['median_len_success'])} | {fmt(s['val_action_acc'])} | {fmt(e['S7N4']['closed_loop_success'])} | {fmt(e['S8N6']['closed_loop_success'])} |"
        )

    if scaling and "curves" in scaling:
        lines += [
            "",
            "### 2.2 Step-Matched 4-Point Data Efficiency (`10% / 20% / 50% / 100%`, 16,534 transitions/epoch)",
            "",
            "Each sub-data fraction (`10%` = 450 ep, `20%` = 900 ep, `50%` = 2,250 ep) samples 16,534 transitions per epoch (`130` optimizer updates at batch size 128) to decouple sample diversity from gradient-step count (`reports/b6_georel_scaling.json`).",
            "",
            "| Method | 10% S6N3 | 20% S6N3 | 50% S6N3 | 100% S6N3 | 10% S7N4 | 20% S7N4 | 50% S7N4 | 100% S7N4 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for key, label, _ in MODELS:
            c = scaling["curves"][key]
            s6 = [fmt(c[f]["S6N3"]["closed_loop_success"]) for f in ("f010", "f020", "f050", "f100")]
            s7 = [fmt(c[f]["S7N4"]["closed_loop_success"]) for f in ("f010", "f020", "f050", "f100")]
            lines.append(f"| {label} | " + " | ".join(s6 + s7) + " |")
        c_s7_f010 = fmt_pp(scaling["curves"]["s3_map1h_relbias"]["f010"]["S7N4"]["closed_loop_success"]["mean"] - scaling["curves"]["s2_map1h"]["f010"]["S7N4"]["closed_loop_success"]["mean"])
        c_s7_f020 = fmt_pp(scaling["curves"]["s3_map1h_relbias"]["f020"]["S7N4"]["closed_loop_success"]["mean"] - scaling["curves"]["s2_map1h"]["f020"]["S7N4"]["closed_loop_success"]["mean"])
        c_s7_f050 = fmt_pp(scaling["curves"]["s3_map1h_relbias"]["f050"]["S7N4"]["closed_loop_success"]["mean"] - scaling["curves"]["s2_map1h"]["f050"]["S7N4"]["closed_loop_success"]["mean"])
        scaling_tradeoff = f" Low-data OOD (`S7N4`) `ABC − AB`: 10% {c_s7_f010}, 20% {c_s7_f020}, 50% {c_s7_f050}."
    else:
        scaling_tradeoff = ""

    lines += [
        "",
        f"**Honest `AB vs ABC` Tradeoff Interpretation:** Compare the full primary method `ABC` against `BC30` first (`S6N3` `+16.11 pp`, `S7N4` `+24.67 pp`, `S8N6` `+32.33 pp`, `3/3` seeds positive). Isolating Component **C** (`ABC − AB` on `4090`) gives **{c_deltas}**.{scaling_tradeoff} Thus **A+B drives the primary leap over `BC30`**, whereas **C exhibits a genuine non-monotonic capacity/generalization tradeoff**: C attains the highest validation accuracy (`0.984` vs `0.979`), lowest heuristic grounding failures (`1.667` vs `2.000/300`), and `3/3` on `4501` & `4516` (`4090`), at the cost of `+4,965` parameters and `-0.56` to `-5.11 pp` OOD/low-data transfer relative to `AB` (and both trail pure multiplicative `A` on `S7N4`/`S8N6`). We do not claim C is proven necessary, and 3 training seeds cannot establish statistical significance for small deltas. `FiLM` (`0.959` S6N3, `0.900` S7N4) remains a strong alternative channel-conditioning control.",
    ]

    if extra and "reproduction_4090_vs_machine13" in extra:
        rep = extra["reproduction_4090_vs_machine13"]
        lines += [
            "",
            "### 2.3 Cross-Host Reproduction Verification (`4090` vs Historical `ai-precog-machine13` @ `2db3a85`)",
            "",
            "Both hosts used byte-identical `data/expert_5000.pkl` (`SHA256: a57bdcd107d1...`) and `OMP_NUM_THREADS=1`; minor CPU/Python differences (`4090` EPYC Py `3.12.14` vs `machine13` Py `3.12.3`) yield small expected drift while preserving every qualitative conclusion (`AB` > `ABC` on OOD `S7N4`/`S8N6` and low-data `S7N4`; `ABC` lowest grounding failures and highest `val_acc`). Canonical metrics in this report reflect the reproducible on-disk `4090` checkpoints matching frozen `BC30/A/FiLM`.",
            "",
            "| Variant | Metric | `ai-precog-machine13` (`2db3a85`) | `4090` Rerun (canonical) | Δ (`4090 − m13`) |",
            "|---|---|---:|---:|---:|",
        ]
        for vkey, vname in (("s3_map1h_relbias", "ABC"), ("s2_map1h", "AB")):
            vr = rep['models'][vkey]
            for env in ("S6N3", "S7N4", "S8N6"):
                m13 = vr["full_100"][env]["ai_precog_machine13_2db3a85"]
                r40 = vr["full_100"][env]["4090_hkust_rerun"]
                lines.append(f"| {vname} | {env} (100%) | {fmt(m13)} | {fmt(r40)} | {vr['full_100'][env]['delta_pp']:+.2f} pp |")
            for env in ("S6N3", "S7N4"):
                m13 = vr["f020"][env]["ai_precog_machine13_2db3a85"]
                r40 = vr["f020"][env]["4090_hkust_rerun"]
                lines.append(f"| {vname} | {env} (20%) | {fmt(m13)} | {fmt(r40)} | {vr['f020'][env]['delta_pp']:+.2f} pp |")

    lines += [
        "",
        "## 3. Heuristic Failure Taxonomy & Complete 10-Case Audit",
        "",
        "Failure categories (`src/render_episodes.py:classify_failure`) are heuristic behavioral diagnoses, not proofs of exclusive internal causes.",
        "",
        "| Method | Total failures /300 | Grounding-related | Coverage/loop-related |",
        "|---|---:|---:|---:|",
    ]
    for key, label, _ in MODELS:
        f = res["failures"][key]
        lines.append(f"| {label} | {fmt(f['total_failures'])} | {fmt(f['repr_failures'])} | {fmt(f['cov_failures'])} |")

    if extra and "diagnostic_cases_all10" in extra:
        dc = extra["diagnostic_cases_all10"]
        lines += [
            "",
            "| Case | Mission | Role | " + " | ".join(labels[k] for k, _, _ in MODELS) + " |",
            "|---|---|---|" + "---:|" * len(MODELS),
        ]
        role_map = {
            4501: "Detour around obstacle",
            4502: "Crowded distractors",
            4516: "Same-color distractor",
            4560: "Nearest-distractor shortcut",
            4565: "Blocking same-color balls",
            4568: "Behind-back 7×7 blind spot",
            4570: "Three diff-color balls",
            4582: "Blue/purple near-color box",
            4630: "Approach-then-lost",
            4716: "Orientation lock",
        }
        for seed in ALL10_SEEDS:
            skey = str(seed)
            mission = dc["worlds"][skey]["mission"]
            cells = []
            for key, _, _ in MODELS:
                c = dc["by_model"][key][skey]
                cells.append(f"{c['solved']}/{c['total']}")
            lines.append(f"| `{seed}` | `{mission}` | {role_map[seed]} | " + " | ".join(cells) + " |")
        lines += [
            "",
            "All 10 case counts are verified directly on `4090` checkpoints (`reports/b6_georel_extra_probes.json#/diagnostic_cases_all10`, zero missing cells). **Key checks:** `BC30` solves blind-spot case `4568` in **`1/3`** runs (`seed 1`, 3 steps `['right', 'forward', 'right']`), so no universal single-frame impossibility claim follows. On `4090`, `ABC` solves `4501` (`3/3`, `[8,8,8]`), `4502` (`3/3`, `[7,7,7]`), `4516` (`3/3`, `[8,8,8]`), and `4582` (`3/3`, `[4,4,4]`), while missing `4716` (`2/3`, seed 2 `turn_oscillation`); `AB` misses `4501` (`2/3`, seed 0 `forward_stall`) and `4516` (`2/3`, seed 2 `distractor_priority` 2-state oscillation). On historical `ai-precog-machine13` (`2db3a85`), `AB` solved `4501` `3/3` & `4516` `2/3` while `ABC` solved `4501` `2/3` (seed 2 `turn_oscillation`) & `4516` `2/3` (seed 0 `distractor_priority` oscillation) — full step traces are archived in `reports/b6_georel_extra_probes.json#/failure_deep_dive`.",
        ]
    else:
        lines += ["", "| Case | " + " | ".join(labels[k] for k, _, _ in MODELS) + " |", "|---|" + "---:|" * len(MODELS)]
        for seed in CASE_SEEDS:
            cells = []
            for key, _, _ in MODELS:
                c = res["failures"][key]["cases"].get(str(seed))
                cells.append(f"{c['solved']}/{c['total']}" if c else "—")
            lines.append(f"| {seed} | " + " | ".join(cells) + " |")

    if extra and "per_mission_breakdown_all5" in extra:
        pm_all = extra["per_mission_breakdown_all5"]
        pm = pm_all["models"]
        low_cov = ", ".join(f"`{m}`" for m in pm_all.get("low_train_coverage_missions", []))
        lines += [
            "",
            "## 4. Per-Mission S6N3 Breakdown (Pooled 900 Episodes across 3 Seeds)",
            "",
            f"Aggregated across the 300 unseen `S6N3` test seeds × 3 initialization seeds (`n = 900` episodes per model; `reports/b6_georel_extra_probes.json#/per_mission_breakdown_all5`). Low-training-coverage caveat (`n_train < 20` in `data/expert_5000.pkl`): {low_cov}.",
            "",
            "| Dimension | Group | Pooled `n` | " + " | ".join(labels[k] for k, _, _ in MODELS) + " |",
            "|---|---|---:|" + "---:|" * len(MODELS),
        ]
        for dim_label, grp_key in (("Article", "by_article"), ("Color", "by_color"), ("Object", "by_object")):
            for gname, gstats in pm["bc30"][grp_key].items():
                vals = [f"{pm[k][grp_key][gname]['success_rate']:.3f}" for k, _, _ in MODELS]
                lines.append(f"| {dim_label} | `{gname}` | {gstats['n']} | " + " | ".join(vals) + " |")

    lines += [
        "",
        "## 5. Targeted Diagnostic Probes",
        "",
        "- **Probe 1 (Language responsiveness):** Hold `(image, direction)` fixed on 183 test states containing alternative candidate objects (`138` same-type different-color pairs, `59` same-color different-type pairs) and swap target words. Action flip rates measure **responsiveness, not correctness**.",
        "- **Navigation-information check:** Component B preserves raw `H` at concatenation (`[H; M]`), tested empirically on detour case `4501` (`ABC 3/3`, `AB 2/3` on `4090`, vs multiplicative `A 1/3`); preservation at the concat boundary does not guarantee downstream navigation success.",
        "- **Relation contribution check:** Comparing `AB` vs `ABC` directly tests Component C; non-monotonic / negative OOD deltas are reported candidly above.",
        "",
        "| Method | Color-swap flip rate (`n=138`) | Type-swap flip rate (`n=59`) |",
        "|---|---:|---:|",
    ]
    if extra and "probe1_counterfactual_all5" in extra:
        p1_all = extra["probe1_counterfactual_all5"]["models"]
        for key, label, _ in MODELS:
            p = p1_all[key]
            lines.append(f"| {label} | {fmt(p['color_swap_rate'])} | {fmt(p['type_swap_rate'])} |")
    else:
        for key in NEW_VARIANTS:
            p = res["probe1_counterfactual"][key]
            lines.append(f"| {labels[key]} | {fmt(p['color_swap_rate'])} | {fmt(p['type_swap_rate'])} |")

    lines += [
        "",
        "**Supplementary feature-geometry note:** Unified 5-model `t=0` feature-geometry measurements (`134 S6N3` / `108 S8N6` scenes) are stored in `reports/b6_georel_extra_probes.json#/probe2_feature_geometry_all5` (and AB/ABC copies in `b6_georel_results.json#/probe2_feature_geometry`). **Scientific boundaries:** (1) `h_mod` L2 norm ratios have fundamentally different semantics across multiplicative (`M ⊙ H` in `A`, `(1+Δγ)⊙H+Δβ` in `FiLM`) vs concatenated (`[H; M]` in `AB`/`ABC`) representations and **must never be ranked cross-operator** as a universal grounding score; (2) do not mix numbers across `eval_georel.py` and the older `b2_attn/probe_feature_mechanics.py` (which uses 150 multi-turn scenes and `bg = empty` only); (3) 2D relative position bias in C shares offset biases across grid locations but **does not imply strict translation equivariance** of the entire finite-view policy with `Flatten`.",
        "",
        "## 6. Evidence, Figures & Provenance",
        "",
        "- **Core & extended JSONs:** `reports/b6_georel_results.json` (canonical 5-model evaluation + AB/ABC probes), `reports/b6_georel_scaling.json` (`10/20/50/100%` 5-model curves), `reports/b6_georel_extra_probes.json` (5-model Probe 1 & unified Probe 2, all 10 cases, deep-dive failure traces, pooled per-mission breakdown, `4090` vs `ai-precog-machine13` reproduction), `reports/b6_georel_episodes.json` (compact per-episode trajectories).",
        "- **300-DPI figures & vector schematic (`reports/figures/b6_georel_unified/`):** `b6_attention_comparison.png`, `b6_scaling_curves.png`, `b6_learning_curves.png`, `b6_abc_architecture.svg` / `.png`.",
        "- **Demo video:** `videos/demo_abc_mainline.gif` (`39.6 s`, `149` frames, side-by-side unseen rollouts on `4502 / 4501 / 4516 / 4568` with verified `[solved/3]` counts including `BC30 1/3` on `4568`); baseline-only archive in `videos/demo_all.gif` (`49 s`).",
        "- **Frozen baselines & controls:** `reports/baseline_report.md`, `reports/baseline_eval.json`, `reports/s7n4_transfer.json`, `reports/b2_attn_v2_{eval,f020_eval,failures,probe,scaling}.json`, `reports/b5_data_eff_{eval,s7n4}.json`.",
        "- **Run provenance & archives:** All 24 `runs/b6_georel_*` checkpoints on `4090` (`hkust-ESC8000A-E11`, Python `3.12.14`, Torch `2.15.0+cpu`, MiniGrid `3.2.0`, Gymnasium `1.4.0`) share `dataset_sha256=a57bdcd107d1...` and clean `git_commit=2db3a85...`. Prior historical `ai-precog-machine13` (`Python 3.12.3`, `git_commit=unknown`) measurements remain documented for auditability. Sealed prior mainlines: `archive/film-mainline` (`v1.0-film-archive` @ `30bcb35`) and `archive/attn-v2-mainline` (`v2.0-attn-v2-archive` @ `2e143d6`).",
        "- **Narrative specification:** `docs/ATTENTION_STORY.md` (note: archived `presentation/` slides & untracked `FINAL_REPORT_*` drafts predate the ABC mainline and require rebuilding before final presentation/report export).",
        "",
    ]
    md = out_dir / "b6_georel_summary.md"
    md.write_text("\n".join(lines), encoding="utf-8")
    return md


def _style_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "xtick.color": "#1E293B",
            "ytick.color": "#1E293B",
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#CBD5E1",
            "svg.hashsalt": "b6_georel_unified",
        }
    )
    return plt


def _plot_comparison(res: dict, extra: dict | None, fig_dir: Path) -> Path:
    plt = _style_matplotlib()
    import numpy as np

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.4), dpi=300)
    keys = list(PLOT_ORDER)
    names = ["BC30", "FiLM", "A\n(Spatial-SS)", "AB\n(Map-Inject)", "ABC\n(Primary)"]
    x = np.arange(len(keys))

    # Panel A: Full-data S6N3 / S7N4 / S8N6
    ax = axes[0]
    env_specs = (("S6N3", "#1D4ED8"), ("S7N4", "#0D9488"), ("S8N6", "#D97706"))
    w = 0.26
    for j, (env, col) in enumerate(env_specs):
        stats = [res["eval"][k][env]["closed_loop_success"] for k in keys]
        means = [m["mean"] for m in stats]
        sds = [m["sd"] for m in stats]
        pos = x + (j - 1) * w
        bars = ax.bar(pos, means, w, yerr=sds, capsize=2.5, label=env, color=col, edgecolor="white", linewidth=0.5, error_kw={"elinewidth": 1.0, "ecolor": "#1E293B"})
        for b, m, sd in zip(bars, means, sds):
            ax.text(b.get_x() + b.get_width() / 2, m + sd + 0.015, f"{m:.2f}", ha="center", va="bottom", fontsize=6.8, color="#1E293B", rotation=90)
    ax.set_title("(a) Full-Data Success Across Scales")
    ax.set_ylabel("Closed-loop success (mean ± SD)")
    ax.set_ylim(0.0, 1.26)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.legend(loc="upper center", fontsize=8.5, ncol=3, framealpha=0.95)

    # Panel B: Complete 5-model Probe 1 counterfactual responsiveness
    ax = axes[1]
    if extra and "probe1_counterfactual_all5" in extra:
        p1 = extra["probe1_counterfactual_all5"]["models"]
        c_means = [p1[k]["color_swap_rate"]["mean"] for k in keys]
        c_sds = [p1[k]["color_swap_rate"]["sd"] for k in keys]
        t_means = [p1[k]["type_swap_rate"]["mean"] for k in keys]
        t_sds = [p1[k]["type_swap_rate"]["sd"] for k in keys]
        w2 = 0.34
        b1 = ax.bar(x - w2 / 2, c_means, w2, yerr=c_sds, capsize=2.5, label="Color-swap (n=138)", color="#7C3AED", edgecolor="white", linewidth=0.5, error_kw={"elinewidth": 1.0, "ecolor": "#1E293B"})
        b2 = ax.bar(x + w2 / 2, t_means, w2, yerr=t_sds, capsize=2.5, label="Type-swap (n=59)", color="#0EA5E9", edgecolor="white", linewidth=0.5, error_kw={"elinewidth": 1.0, "ecolor": "#1E293B"})
        for bars, ms, sds in ((b1, c_means, c_sds), (b2, t_means, t_sds)):
            for b, m, sd in zip(bars, ms, sds):
                ax.text(b.get_x() + b.get_width() / 2, m + sd + 0.010, f"{m:.3f}", ha="center", va="bottom", fontsize=7.2, color="#1E293B")
        ax.set_title("(b) Probe 1: Counterfactual Swap Flip Rate")
        ax.set_ylabel("Action flip rate (responsiveness, not correctness)")
        ax.set_ylim(0.0, 0.48)
        ax.legend(loc="upper left", fontsize=8.5, framealpha=0.95)
    else:
        for j, env in enumerate(("S6N3", "S7N4")):
            v = [res["f020"][k][env]["closed_loop_success"] for k in keys]
            ax.bar(x + (j - 0.5) * 0.34, [m["mean"] for m in v], 0.34, yerr=[m["sd"] for m in v], capsize=2.5, label=env, color=("#1D4ED8", "#0D9488")[j])
        ax.set_title("(b) 20% Training Episodes (Update-Matched)")
        ax.set_ylabel("Closed-loop success (mean ± SD)")
        ax.set_ylim(0.0, 1.08)
        ax.legend(fontsize=8.5)

    # Panel C: Heuristic S6N3 failures
    ax = axes[2]
    rep = np.array([res["failures"][k]["repr_failures"]["mean"] for k in keys])
    cov = np.array([res["failures"][k]["cov_failures"]["mean"] for k in keys])
    tot = rep + cov
    tot_sd = np.array([res["failures"][k]["total_failures"]["sd"] for k in keys])
    ax.bar(x, rep, 0.56, color="#DC2626", alpha=0.88, label="Grounding-related", edgecolor="white", linewidth=0.5)
    ax.bar(x, cov, 0.56, bottom=rep, color="#3B82F6", alpha=0.88, label="Coverage / loops", edgecolor="white", linewidth=0.5)
    ax.errorbar(x, tot, yerr=tot_sd, fmt="none", ecolor="#1E293B", elinewidth=1.0, capsize=3)
    for xi, r, c, t, sd in zip(x, rep, cov, tot, tot_sd):
        ax.text(xi, t + sd + 1.2, f"{t:.1f}\n({r:.1f}+{c:.1f})", ha="center", va="bottom", fontsize=7.6, color="#1E293B")
    ax.set_title("(c) Heuristic S6N3 Failure Taxonomy")
    ax.set_ylabel("Mean failures / 300 episodes")
    ax.set_ylim(0, max(tot + tot_sd) * 1.18)
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.95)

    for ax in axes:
        ax.set_xticks(x, names, fontsize=8.8)
        ax.grid(axis="y", alpha=0.22, linestyle="--")
        ax.set_axisbelow(True)

    fig.suptitle(
        "ABC Attention Fusion vs Controls · 4090 Reproducible Checkpoints (n = 3 seeds, 300 unseen episodes/env, ddof = 0)",
        fontsize=12.2,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    png = fig_dir / "b6_attention_comparison.png"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return png


def _plot_scaling(scaling: dict, fig_dir: Path) -> Path:
    plt = _style_matplotlib()
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300, sharey=False)
    frac_tags = ("f010", "f020", "f050", "f100")
    xlabels = ["10%\n(450 ep)", "20%\n(900 ep)", "50%\n(2,250 ep)", "100%\n(4,500 ep)"]
    x_base = np.arange(len(frac_tags), dtype=float)
    markers = {"bc30": "o", "film_nwd": "s", "spatial_softmax_attn": "^", "s2_map1h": "D", "s3_map1h_relbias": "*"}
    msizes = {"bc30": 6.5, "film_nwd": 6.2, "spatial_softmax_attn": 6.8, "s2_map1h": 6.2, "s3_map1h_relbias": 9.5}
    dodges = {"bc30": -0.06, "film_nwd": -0.03, "spatial_softmax_attn": 0.0, "s2_map1h": 0.03, "s3_map1h_relbias": 0.06}

    for ax, env, title, ylim in (
        (axes[0], "S6N3", "(a) In-Distribution Scaling: S6N3 (6×6, N=3)", (0.66, 1.03)),
        (axes[1], "S7N4", "(b) Zero-Shot OOD Transfer Scaling: S7N4 (7×7, N=4)", (0.50, 1.03)),
    ):
        for key in PLOT_ORDER:
            c = scaling["curves"][key]
            means = [c[f][env]["closed_loop_success"]["mean"] for f in frac_tags]
            sds = [c[f][env]["closed_loop_success"]["sd"] for f in frac_tags]
            lw = 2.4 if key == "s3_map1h_relbias" else (2.0 if key == "s2_map1h" else 1.7)
            ls = "--" if key == "bc30" else "-"
            z = 6 if key == "s3_map1h_relbias" else (5 if key == "s2_map1h" else 4)
            ax.errorbar(
                x_base + dodges[key],
                means,
                yerr=sds,
                label=SHORT_LABELS[key],
                color=PALETTE[key],
                marker=markers[key],
                markersize=msizes[key],
                linewidth=lw,
                linestyle=ls,
                capsize=3,
                elinewidth=1.0,
                alpha=0.95,
                zorder=z,
            )

        if env == "S6N3":
            bc100 = scaling["curves"]["bc30"]["f100"]["S6N3"]["closed_loop_success"]["mean"]
            fi100 = scaling["curves"]["film_nwd"]["f100"]["S6N3"]["closed_loop_success"]["mean"]
            ax.axhline(bc100, color="#64748B", linestyle=":", linewidth=1.1, alpha=0.85)
            ax.text(2.55, bc100 + 0.007, f"100% BC30 ({bc100:.3f})", ha="right", fontsize=8.1, color="#475569")
            ax.axhline(fi100, color="#D97706", linestyle=":", linewidth=1.1, alpha=0.85)
            ax.text(0.02, fi100 + 0.008, f"100% FiLM ({fi100:.3f})", ha="left", fontsize=8.1, color="#B45309")

            abc10 = scaling["curves"]["s3_map1h_relbias"]["f010"]["S6N3"]["closed_loop_success"]["mean"]
            ax.annotate(
                f"ABC @ 10%: {abc10:.3f}",
                xy=(0.06, abc10),
                xytext=(0.18, 0.895),
                fontsize=8.2,
                fontweight="bold",
                color=PALETTE["s3_map1h_relbias"],
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFFFFF", "edgecolor": "#DDD6FE", "alpha": 0.95},
                arrowprops={"arrowstyle": "->", "color": PALETTE["s3_map1h_relbias"], "lw": 1.1},
            )
        else:
            ab50 = scaling["curves"]["s2_map1h"]["f050"]["S7N4"]["closed_loop_success"]["mean"]
            abc50 = scaling["curves"]["s3_map1h_relbias"]["f050"]["S7N4"]["closed_loop_success"]["mean"]
            ax.annotate(
                f"50% S7N4: AB ({ab50:.3f}) > ABC ({abc50:.3f})\nHonest OOD tradeoff of Component C",
                xy=(2.06, abc50 + 0.005),
                xytext=(0.08, 0.945),
                fontsize=8.0,
                color="#1E293B",
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "alpha": 0.96},
                arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 1.0, "connectionstyle": "arc3,rad=-0.12"},
            )

        ax.set_title(title)
        ax.set_xticks(x_base, xlabels, fontsize=9.0)
        ax.set_ylabel("Closed-loop success (mean ± SD)")
        ax.set_ylim(*ylim)
        ax.grid(axis="y", alpha=0.24, linestyle="--")
        ax.set_axisbelow(True)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=5, fontsize=9.0, framealpha=0.95)
    fig.suptitle(
        "4-Point Step-Matched Data Efficiency (16,534 sampled transitions / epoch · 3 seeds · 300 unseen episodes)",
        fontsize=11.8,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    png = fig_dir / "b6_scaling_curves.png"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return png


def _plot_learning_curves(fig_dir: Path) -> Path | None:
    plt = _style_matplotlib()
    import numpy as np

    histories = {}
    for key in PLOT_ORDER:
        pat = HISTORY_PATTERNS[key]
        runs = []
        for s in (0, 1, 2):
            p = ROOT / pat.format(s=s)
            if not p.exists():
                return None
            runs.append(json.loads(p.read_text(encoding="utf-8")))
        histories[key] = runs

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)
    epochs = np.arange(1, 31)

    for key in PLOT_ORDER:
        col = PALETTE[key]
        lw = 2.2 if key == "s3_map1h_relbias" else (1.9 if key == "s2_map1h" else 1.55)
        tr_loss = np.array([[ep["train_loss"] for ep in run[:30]] for run in histories[key]], dtype=float)
        va_loss = np.array([[ep["val_loss"] for ep in run[:30]] for run in histories[key]], dtype=float)
        va_acc = np.array([[ep["val_acc"] for ep in run[:30]] for run in histories[key]], dtype=float)

        # Panel A: Val loss (solid + ribbon) & Train loss (dotted mean)
        va_m, va_sd = va_loss.mean(axis=0), va_loss.std(axis=0, ddof=0)
        tr_m = tr_loss.mean(axis=0)
        axes[0].plot(epochs, va_m, color=col, linewidth=lw, label=SHORT_LABELS[key])
        axes[0].fill_between(epochs, np.maximum(va_m - va_sd, 0), va_m + va_sd, color=col, alpha=0.12)
        axes[0].plot(epochs, tr_m, color=col, linewidth=1.0, linestyle=":", alpha=0.75)

        # Panel B: Val accuracy (solid + ribbon + faint individual seeds)
        acc_m, acc_sd = va_acc.mean(axis=0), va_acc.std(axis=0, ddof=0)
        axes[1].plot(epochs, acc_m, color=col, linewidth=lw, label=SHORT_LABELS[key])
        axes[1].fill_between(epochs, acc_m - acc_sd, np.minimum(acc_m + acc_sd, 1.0), color=col, alpha=0.14)
        for s in range(3):
            best_i = int(np.argmax(va_acc[s]))
            axes[1].scatter([epochs[best_i]], [va_acc[s, best_i]], color=col, s=24, edgecolor="white", linewidth=0.5, zorder=6)

    axes[0].set_title("(a) Cross-Entropy Loss (Solid: Val ± SD · Dotted: Train)")
    axes[0].set_xlabel("Training epoch (full 30-epoch schedule)")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].set_xlim(1, 30)
    axes[0].set_ylim(0.0, 0.72)
    axes[0].grid(alpha=0.22, linestyle="--")

    axes[1].set_title("(b) Hold-Out Val Action Accuracy (Checkpoint Criterion)")
    axes[1].set_xlabel("Training epoch (dots mark per-seed selected checkpoints)")
    axes[1].set_ylabel("Validation action accuracy (4000:4500)")
    axes[1].set_xlim(1, 30)
    axes[1].set_ylim(0.62, 1.005)
    axes[1].grid(alpha=0.22, linestyle="--")

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=5, fontsize=9.0, framealpha=0.95)
    fig.suptitle(
        "3-Seed Training & Validation Dynamics Across All 5 Controlled Models (100% Data, Adam lr=1e-3, wd=0)",
        fontsize=11.8,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    png = fig_dir / "b6_learning_curves.png"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return png


def _plot_abc_architecture(fig_dir: Path) -> tuple[Path, Path]:
    plt = _style_matplotlib()
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(16.6, 7.2), dpi=300)
    ax.set_xlim(0.0, 16.6)
    ax.set_ylim(-0.48, 6.82)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_color="#0F172A", body_color="#334155", lw=1.4, fontsize_t=9.2, fontsize_b=7.9, title_y=0.72, body_y=0.31):
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.05,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
        )
        ax.add_patch(patch)
        if body:
            ax.text(x + w / 2, y + h * title_y, title, ha="center", va="center", fontsize=fontsize_t, fontweight="bold", color=title_color, zorder=4)
            ax.text(x + w / 2, y + h * body_y, body, ha="center", va="center", fontsize=fontsize_b, color=body_color, linespacing=1.30, zorder=4)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fontsize_t, fontweight="bold", color=title_color, zorder=4)

    def arrow(p1, p2, color="#475569", lw=1.5, rad=0.0, ls="-"):
        arr = FancyArrowPatch(
            p1, p2,
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=6.2,head_width=3.6",
            color=color, linewidth=lw, linestyle=ls, zorder=5,
        )
        ax.add_patch(arr)

    # Title banner
    ax.text(8.3, 6.52, "Single-Frame ABC Attention Fusion Pipeline (GeoRelBCNet · s3_map1h_relbias)", ha="center", va="center", fontsize=13.4, fontweight="bold", color="#0F172A")
    ax.text(8.3, 6.16, "Primary Modification vs BC30 Late-Concat Baseline (223,071 → 230,436 params, +7,365; all weights trained end-to-end)", ha="center", va="center", fontsize=9.3, color="#475569")

    # Main modification outer frame
    mod_frame = FancyBboxPatch(
        (3.55, 1.55), 9.40, 4.22,
        boxstyle="round,pad=0.05,rounding_size=0.18",
        facecolor="#F8FAFC", edgecolor="#6366F1", linewidth=1.6, linestyle="--", zorder=1,
    )
    ax.add_patch(mod_frame)
    ax.text(3.78, 5.56, "ABC Early Spatial-Relational Fusion Block (Inserted Between ReLU(Conv1) and Flatten)", ha="left", va="center", fontsize=8.9, fontweight="bold", color="#4338CA", zorder=2)

    # Left column: Inputs & Stems
    box(0.25, 3.92, 2.85, 1.42, "Visual Stem (BCNet-aligned)", "7×7×3 grid → ObjEmb(11→8)\nConv1(24→32, 3×3) + ReLU\nH ∈ ℝ³²×⁷×⁷", "#EFF6FF", "#3B82F6")
    box(0.25, 2.02, 2.85, 1.32, "Language Stem (Unchanged)", "5 tokens (14-word vocab)\nMasked MeanPool Emb(14→32)\nℓ ∈ ℝ³² (448 params)", "#FEF3C7", "#D97706")
    box(0.25, 0.78, 2.85, 0.86, "Agent Heading", "4-way discrete dir → One-Hot\nd ∈ ℝ⁴", "#F1F5F9", "#64748B", title_y=0.69, body_y=0.29)

    # Module A: 1-Head Spatial Pointer (generous width = 2.85)
    box(3.88, 2.08, 2.85, 1.52, "A · 1-Head Spatial Pointer", "q = W_q ℓ,   k = Conv1×1(H)\nM = 49 · softmax₄₉(⟨q,k⟩ / √32)\nM ∈ ℝ¹×⁷×⁷   (+2,112 params)", "#CCFBF1", "#0D9488", title_color="#115E59")

    # Module B: Raw-Feature Concat + Conv2 (width = 2.50)
    box(7.15, 3.70, 2.50, 1.50, "B · Raw-Feature Concat", "Concat [H ; M] ∈ ℝ³³×⁷×⁷\nConv2(33→32, 3×3) + ReLU\nH₂ ∈ ℝ³²×⁷×⁷  (+288 params)", "#DBEAFE", "#2563EB", title_color="#1E3A8A")

    # Vertical dashed AB ablation cut line
    ax.plot([9.90, 9.90], [1.68, 5.38], color="#2563EB", linestyle=":", linewidth=1.7, zorder=2)
    ax.text(9.90, 1.82, "AB = ABC − C\n(225,471 params)", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#1D4ED8", bbox={"boxstyle": "round,pad=0.24", "facecolor": "#EFF6FF", "edgecolor": "#93C5FD"}, zorder=5)

    # Module C: 4-Head 2D RelBias Self-Attention (width = 2.60)
    box(10.16, 3.45, 2.60, 1.80, "C · 4-Head RelBias Attn", "LN → 49×49 4-Head QKV Attn\n+ 13×13 2D RelBias B[h,Δy,Δx]\nH_out = H₂ + α_rel · OutProj\n(α_rel init 0;  +4,965 params)", "#EDE9FE", "#7C3AED", title_color="#5B21B6", title_y=0.79, body_y=0.35)

    # Right column: Policy Head (width = 2.95)
    box(13.40, 2.90, 2.95, 2.30, "Policy Trunk & Head", "Flatten(H_out) ∈ ℝ¹⁵⁶⁸\nConcat [v ; ℓ ; d] ∈ ℝ¹⁶⁰⁴\nLinear(1604→128) + ReLU\nLinear(128→7) → Action Logits", "#F1F5F9", "#334155", title_y=0.78, body_y=0.36)

    # Routing Arrows (clean orthogonal / elbow routing — zero text collisions!)
    # 1. H -> B (uncorrupted raw-feature skip)
    arrow((3.10, 4.72), (7.15, 4.72), color="#2563EB", lw=1.8)
    ax.text(5.32, 4.86, "Uncorrupted raw H (32 ch)", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#1D4ED8")

    # 2. H -> A (clean orthogonal tap from x=3.35 down to A's left side y=3.15)
    ax.plot([3.34, 3.34], [4.72, 3.15], color="#0D9488", linewidth=1.5, zorder=2)
    ax.scatter([3.34], [4.72], color="#0D9488", s=22, zorder=6)
    arrow((3.34, 3.15), (3.88, 3.15), color="#0D9488", lw=1.5)

    # 3. l -> A (straight horizontal into A's left side y=2.55)
    arrow((3.10, 2.55), (3.88, 2.55), color="#D97706", lw=1.6)

    # 4. A -> B (clean elbow from A's right side x=6.73 -> x=6.96 -> up to B's left side y=4.12)
    ax.plot([6.73, 6.95, 6.95], [2.84, 2.84, 4.12], color="#0D9488", linewidth=1.6, zorder=2)
    arrow((6.95, 4.12), (7.15, 4.12), color="#0D9488", lw=1.6)
    ax.text(7.02, 2.84, " M (1 ch)", ha="left", va="center", fontsize=8.0, fontweight="bold", color="#0F766E")

    # 5. B -> C
    arrow((9.65, 4.42), (10.16, 4.42), color="#7C3AED", lw=1.7)

    # 6. C -> Policy Head
    arrow((12.76, 4.32), (13.40, 4.32), color="#334155", lw=1.7)

    # 7. l -> Policy Head (bottom dashed rail cleanly below outer frame)
    ax.plot([3.10, 3.26, 3.26, 13.12, 13.12], [2.20, 2.20, 1.24, 1.24, 3.65], color="#D97706", linewidth=1.25, linestyle="--", zorder=2)
    arrow((13.12, 3.65), (13.40, 3.65), color="#D97706", lw=1.35, ls="--")
    ax.text(8.20, 1.30, "Language vector ℓ (32d) retained in late policy trunk", ha="center", va="bottom", fontsize=7.9, color="#B45309")

    # 8. d -> Policy Head (lower solid rail)
    ax.plot([3.10, 13.24, 13.24], [0.96, 0.96, 3.22], color="#64748B", linewidth=1.25, linestyle="-", zorder=2)
    arrow((13.24, 3.22), (13.40, 3.22), color="#64748B", lw=1.35)

    # Bottom summary pills (generously separated from footnote below)
    pills = [
        ("BC30 Baseline", "223,071 params · Late concat only", "#F1F5F9", "#64748B"),
        ("FiLM Control", "225,183 params · (1+Δγ)⊙H + Δβ", "#FEF3C7", "#D97706"),
        ("A (Spatial-SS)", "225,183 params · Multiplicative M⊙H", "#CCFBF1", "#0D9488"),
        ("AB (Map-Inject)", "225,471 params · A + B (no C)", "#DBEAFE", "#2563EB"),
        ("ABC (Primary)", "230,436 params · A + B + C", "#EDE9FE", "#7C3AED"),
    ]
    pw = 3.04
    gap = 0.22
    start_x = 0.25
    for i, (t, b, fc, ec) in enumerate(pills):
        box(start_x + i * (pw + gap), 0.04, pw, 0.56, t, b, fc, ec, lw=1.15, fontsize_t=8.3, fontsize_b=7.3, title_y=0.69, body_y=0.29)

    ax.text(
        8.3,
        -0.30,
        "Note: 2D relative bias in C shares offset biases across grid pairs; it does not establish strict translation equivariance of the entire finite-view policy with Flatten.",
        ha="center",
        va="center",
        fontsize=7.7,
        style="italic",
        color="#64748B",
    )

    svg = fig_dir / "b6_abc_architecture.svg"
    png = fig_dir / "b6_abc_architecture.png"
    fig.savefig(svg, format="svg", bbox_inches="tight", metadata={"Date": None})
    fig.savefig(png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return svg, png


def render_summary(res: dict, out_dir: Path | None = None) -> tuple[Path, ...]:
    validate_results(res)
    out_dir = ROOT / "reports" if out_dir is None else Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures/b6_georel_unified"
    fig_dir.mkdir(parents=True, exist_ok=True)

    md = _render_markdown(res, out_dir)
    scaling = load_optional(SCALING_PATH)
    extra = load_optional(EXTRA_PROBES_PATH)

    outputs: list[Path] = [md]
    outputs.append(_plot_comparison(res, extra, fig_dir))
    if scaling and "curves" in scaling:
        outputs.append(_plot_scaling(scaling, fig_dir))
    lc = _plot_learning_curves(fig_dir)
    if lc is not None:
        outputs.append(lc)
    svg, arch_png = _plot_abc_architecture(fig_dir)
    outputs.extend([svg, arch_png])
    return tuple(outputs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--focus-results", action="store_true", help="Filter inherited JSON and repair reference adapters")
    ap.add_argument("--out-dir", type=Path)
    args = ap.parse_args()
    res = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
    if args.focus_results:
        res = assemble_results(res)
        RESULT_PATH.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for path in render_summary(res, args.out_dir):
        print(path)


if __name__ == "__main__":
    main()
