# ABC Attention Fusion — Focused Summary & 5-Model Controlled Benchmark

**Primary modification:** single-frame language-conditioned spatial fusion (**ABC**, `s3_map1h_relbias`, 230,436 params): **A** 1-head spatial pointer map `M = 49·softmax_49(⟨W_q ℓ, W_k H⟩/√C)`, **B** raw-feature/map concatenation `[H; M] → Conv2(33→32)`, and **C** 4-head 2D relative-bias `49×49` self-attention with zero-initialized `rel_scale`. All weights are trained end-to-end (not frozen).
**Primary comparison:** `BC30` vs `ABC` (`s3_map1h_relbias`). `AB` (`s2_map1h`, removing C), `A` (`spatial_softmax_attn`, multiplicative fusion), and `FiLM` (`film_nwd`, alternative channel conditioning) are supporting controls.

**Protocol & Disclosed Deviations (Handbook §5):** 4,500 training (`[0:4000] ∪ [4800:5300]`, disjoint supplement keeping total expert trajectories at exactly 5,000) + 500 validation (`[4000:4500]`) `BabyAIBot` expert episodes (`data/expert_5000.pkl`); Adam `lr=1e-3`, `wd=0`; 3 initialization seeds `{0, 1, 2}`; 300 unseen episodes per environment (`S6N3`: `4500:4800`, `S7N4`/`S8N6`: `10000:10300`); single-threaded CPU (`OMP_NUM_THREADS=1`). All metrics report `mean ± population SD (ddof=0)`. Disclosed deviations: (1) full 30 epochs without `patience=5` early stopping, checkpoint selected strictly by `val_action_acc` (original early-stopped baseline shown below for transparency); (2) `S6N3` test seeds `4500:4800` were observed during earlier branch exploration, so no untouched confirmatory test set is claimed.

**Baseline sanity checks (`reports/baseline_eval.json`):** `always_forward` achieves `56.4%` training action share yet only **`0.060`** closed-loop `S6N3` success (`always_left`: `0.000`; `uniform_random`: `0.543`, median length `13.0`). Single-seed (`seed 0`, vs `baseline_seed0` `0.877`) representation checks: `div255` = `0.700` (val `0.814`), `no_language` = `0.727` (val `0.820`).

## 1. Primary Comparison (`BC30` vs `ABC`) & Original Baseline Anchor

| Method | Params | S6N3 success | Mean return | Median successful length (steps) | Val action accuracy | S7N4 success | S8N6 success |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original Baseline (`patience=5`, frozen) | 223,071 | 0.747 ± 0.093 | 0.656 ± 0.084 | 4.000 ± 0.000 | 0.843 ± 0.033 | 0.674 ± 0.082 | — |
| BC30 | 223,071 | 0.814 ± 0.045 | 0.723 ± 0.037 | 4.000 ± 0.000 | 0.873 ± 0.013 | 0.697 ± 0.056 | 0.490 ± 0.019 |
| ABC: Map + RelBias | 230,436 | **0.976 ± 0.004** | 0.887 ± 0.004 | 3.000 ± 0.000 | 0.984 ± 0.003 | 0.943 ± 0.026 | 0.813 ± 0.014 |

| Method | Seed 0 S6N3 | Seed 1 S6N3 | Seed 2 S6N3 | Paired Δ vs BC30 (`mean ± SD`) |
|---|---:|---:|---:|---:|
| Original Baseline (`patience=5`) | 0.877 | 0.663 | 0.700 | early-stop reference |
| BC30 | 0.877 | 0.797 | 0.770 | — |
| ABC: Map + RelBias | 0.977 | 0.980 | 0.970 | **+0.161 ± 0.044** (3/3 positive) |

## 2. Component Ablations, Alternative Fusion & 4-Point Data Efficiency (`10%–100%`)

A applies multiplicative weighting (`M ⊙ H`). AB replaces it with raw-feature/map concatenation `[H; M] → Conv2`; ABC adds 4-head 2D relative-bias self-attention (C) after `Conv2`. **AB vs ABC isolates C.**

### 2.1 Full-Data 5-Model Controlled Benchmark (`100%` = 4,500 train episodes)

| Method | Role | Params | S6N3 success | Mean return | Median len | Val action acc | S7N4 success | S8N6 success |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| BC30 | Baseline | 223,071 | 0.814 ± 0.045 | 0.723 ± 0.037 | 4.000 ± 0.000 | 0.873 ± 0.013 | 0.697 ± 0.056 | 0.490 ± 0.019 |
| ABC: Map + RelBias | Primary method | 230,436 | 0.976 ± 0.004 | 0.887 ± 0.004 | 3.000 ± 0.000 | 0.984 ± 0.003 | 0.943 ± 0.026 | 0.813 ± 0.014 |
| A: Spatial-Softmax | Fusion-design ablation | 225,183 | 0.971 ± 0.003 | 0.884 ± 0.002 | 3.000 ± 0.000 | 0.981 ± 0.001 | 0.964 ± 0.010 | 0.887 ± 0.018 |
| AB: Map-Inject | Remove C from ABC | 225,471 | 0.979 ± 0.003 | 0.889 ± 0.002 | 3.000 ± 0.000 | 0.979 ± 0.003 | 0.949 ± 0.028 | 0.853 ± 0.050 |
| FiLM | Alternative fusion control | 225,183 | 0.959 ± 0.006 | 0.871 ± 0.005 | 3.000 ± 0.000 | 0.972 ± 0.004 | 0.900 ± 0.021 | 0.738 ± 0.031 |

### 2.2 Step-Matched 4-Point Data Efficiency (`10% / 20% / 50% / 100%`, 16,534 transitions/epoch)

Each sub-data fraction (`10%` = 450 ep, `20%` = 900 ep, `50%` = 2,250 ep) samples 16,534 transitions per epoch (`130` optimizer updates at batch size 128) to decouple sample diversity from gradient-step count (`reports/b6_georel_scaling.json`).

| Method | 10% S6N3 | 20% S6N3 | 50% S6N3 | 100% S6N3 | 10% S7N4 | 20% S7N4 | 50% S7N4 | 100% S7N4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BC30 | 0.722 ± 0.027 | 0.742 ± 0.026 | 0.751 ± 0.023 | 0.814 ± 0.045 | 0.564 ± 0.032 | 0.627 ± 0.021 | 0.634 ± 0.006 | 0.697 ± 0.056 |
| ABC: Map + RelBias | 0.812 ± 0.022 | 0.882 ± 0.030 | 0.968 ± 0.004 | 0.976 ± 0.004 | 0.710 ± 0.017 | 0.802 ± 0.076 | 0.891 ± 0.031 | 0.943 ± 0.026 |
| A: Spatial-Softmax | 0.802 ± 0.007 | 0.898 ± 0.009 | 0.958 ± 0.006 | 0.971 ± 0.003 | 0.732 ± 0.030 | 0.854 ± 0.021 | 0.911 ± 0.036 | 0.964 ± 0.010 |
| AB: Map-Inject | 0.802 ± 0.038 | 0.883 ± 0.012 | 0.970 ± 0.007 | 0.979 ± 0.003 | 0.740 ± 0.038 | 0.853 ± 0.066 | 0.934 ± 0.011 | 0.949 ± 0.028 |
| FiLM | 0.733 ± 0.022 | 0.814 ± 0.023 | 0.929 ± 0.018 | 0.959 ± 0.006 | 0.633 ± 0.064 | 0.750 ± 0.052 | 0.873 ± 0.011 | 0.900 ± 0.021 |

**Honest `AB vs ABC` Tradeoff Interpretation:** Compare the full primary method `ABC` against `BC30` first (`S6N3` `+16.11 pp`, `S7N4` `+24.67 pp`, `S8N6` `+32.33 pp`, `3/3` seeds positive). Isolating Component **C** (`ABC − AB` on `4090`) gives **S6N3 -0.33 pp, S7N4 -0.56 pp, S8N6 -4.00 pp**. Low-data OOD (`S7N4`) `ABC − AB`: 10% -3.00 pp, 20% -5.11 pp, 50% -4.33 pp. Thus **A+B drives the primary leap over `BC30`**, whereas **C exhibits a genuine non-monotonic capacity/generalization tradeoff**: C attains the highest validation accuracy (`0.984` vs `0.979`), lowest heuristic grounding failures (`1.667` vs `2.000/300`), and `3/3` on `4501` & `4516` (`4090`), at the cost of `+4,965` parameters and `-0.56` to `-5.11 pp` OOD/low-data transfer relative to `AB` (and both trail pure multiplicative `A` on `S7N4`/`S8N6`). We do not claim C is proven necessary, and 3 training seeds cannot establish statistical significance for small deltas. `FiLM` (`0.959` S6N3, `0.900` S7N4) remains a strong alternative channel-conditioning control.

### 2.3 Cross-Host Reproduction Verification (`4090` vs Historical `ai-precog-machine13` @ `2db3a85`)

Both hosts used byte-identical `data/expert_5000.pkl` (`SHA256: a57bdcd107d1...`) and `OMP_NUM_THREADS=1`; minor CPU/Python differences (`4090` EPYC Py `3.12.14` vs `machine13` Py `3.12.3`) yield small expected drift while preserving every qualitative conclusion (`AB` > `ABC` on OOD `S7N4`/`S8N6` and low-data `S7N4`; `ABC` lowest grounding failures and highest `val_acc`). Canonical metrics in this report reflect the reproducible on-disk `4090` checkpoints matching frozen `BC30/A/FiLM`.

| Variant | Metric | `ai-precog-machine13` (`2db3a85`) | `4090` Rerun (canonical) | Δ (`4090 − m13`) |
|---|---|---:|---:|---:|
| ABC | S6N3 (100%) | 0.974 ± 0.002 | 0.976 ± 0.004 | +0.11 pp |
| ABC | S7N4 (100%) | 0.944 ± 0.009 | 0.943 ± 0.026 | -0.11 pp |
| ABC | S8N6 (100%) | 0.814 ± 0.009 | 0.813 ± 0.014 | -0.11 pp |
| ABC | S6N3 (20%) | 0.876 ± 0.024 | 0.882 ± 0.030 | +0.67 pp |
| ABC | S7N4 (20%) | 0.802 ± 0.062 | 0.802 ± 0.076 | +0.00 pp |
| AB | S6N3 (100%) | 0.974 ± 0.004 | 0.979 ± 0.003 | +0.44 pp |
| AB | S7N4 (100%) | 0.960 ± 0.003 | 0.949 ± 0.028 | -1.11 pp |
| AB | S8N6 (100%) | 0.829 ± 0.023 | 0.853 ± 0.050 | +2.44 pp |
| AB | S6N3 (20%) | 0.881 ± 0.013 | 0.883 ± 0.012 | +0.22 pp |
| AB | S7N4 (20%) | 0.858 ± 0.053 | 0.853 ± 0.066 | -0.44 pp |

## 3. Heuristic Failure Taxonomy & Complete 10-Case Audit

Failure categories (`src/render_episodes.py:classify_failure`) are heuristic behavioral diagnoses, not proofs of exclusive internal causes.

| Method | Total failures /300 | Grounding-related | Coverage/loop-related |
|---|---:|---:|---:|
| BC30 | 55.667 ± 13.597 | 38.333 ± 5.249 | 17.333 ± 8.994 |
| ABC: Map + RelBias | 7.333 ± 1.247 | 1.667 ± 0.471 | 5.667 ± 0.943 |
| A: Spatial-Softmax | 8.667 ± 0.943 | 3.667 ± 0.471 | 5.000 ± 0.816 |
| AB: Map-Inject | 6.333 ± 0.943 | 2.000 ± 0.816 | 4.333 ± 0.471 |
| FiLM | 12.333 ± 1.886 | 6.333 ± 1.247 | 6.000 ± 0.816 |

| Case | Mission | Role | BC30 | ABC: Map + RelBias | A: Spatial-Softmax | AB: Map-Inject | FiLM |
|---|---|---|---:|---:|---:|---:|---:|
| `4501` | `go to the blue key` | Detour around obstacle | 1/3 | 3/3 | 1/3 | 2/3 | 2/3 |
| `4502` | `go to the purple key` | Crowded distractors | 0/3 | 3/3 | 3/3 | 3/3 | 0/3 |
| `4516` | `go to the purple box` | Same-color distractor | 0/3 | 3/3 | 3/3 | 2/3 | 3/3 |
| `4560` | `go to the green ball` | Nearest-distractor shortcut | 0/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| `4565` | `go to the yellow box` | Blocking same-color balls | 1/3 | 3/3 | 3/3 | 3/3 | 2/3 |
| `4568` | `go to the green ball` | Behind-back 7×7 blind spot | 1/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| `4570` | `go to the grey ball` | Three diff-color balls | 1/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| `4582` | `go to the blue box` | Blue/purple near-color box | 0/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| `4630` | `go to the grey key` | Approach-then-lost | 1/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| `4716` | `go to the yellow key` | Orientation lock | 2/3 | 2/3 | 3/3 | 3/3 | 3/3 |

All 10 case counts are verified directly on `4090` checkpoints (`reports/b6_georel_extra_probes.json#/diagnostic_cases_all10`, zero missing cells). **Key checks:** `BC30` solves blind-spot case `4568` in **`1/3`** runs (`seed 1`, 3 steps `['right', 'forward', 'right']`), so no universal single-frame impossibility claim follows. On `4090`, `ABC` solves `4501` (`3/3`, `[8,8,8]`), `4502` (`3/3`, `[7,7,7]`), `4516` (`3/3`, `[8,8,8]`), and `4582` (`3/3`, `[4,4,4]`), while missing `4716` (`2/3`, seed 2 `turn_oscillation`); `AB` misses `4501` (`2/3`, seed 0 `forward_stall`) and `4516` (`2/3`, seed 2 `distractor_priority` 2-state oscillation). On historical `ai-precog-machine13` (`2db3a85`), `AB` solved `4501` `3/3` & `4516` `2/3` while `ABC` solved `4501` `2/3` (seed 2 `turn_oscillation`) & `4516` `2/3` (seed 0 `distractor_priority` oscillation) — full step traces are archived in `reports/b6_georel_extra_probes.json#/failure_deep_dive`.

## 4. Per-Mission S6N3 Breakdown (Pooled 900 Episodes across 3 Seeds)

Aggregated across the 300 unseen `S6N3` test seeds × 3 initialization seeds (`n = 900` episodes per model; `reports/b6_georel_extra_probes.json#/per_mission_breakdown_all5`). Low-training-coverage caveat (`n_train < 20` in `data/expert_5000.pkl`): `go to a purple key`, `go to a red box`.

| Dimension | Group | Pooled `n` | BC30 | ABC: Map + RelBias | A: Spatial-Softmax | AB: Map-Inject | FiLM |
|---|---|---:|---:|---:|---:|---:|---:|
| Article | `a` | 96 | 0.958 | 1.000 | 1.000 | 1.000 | 1.000 |
| Article | `the` | 804 | 0.797 | 0.973 | 0.968 | 0.976 | 0.954 |
| Color | `blue` | 126 | 0.762 | 0.992 | 0.960 | 0.968 | 0.944 |
| Color | `green` | 135 | 0.793 | 0.948 | 0.941 | 0.956 | 0.933 |
| Color | `grey` | 153 | 0.824 | 0.980 | 0.993 | 1.000 | 1.000 |
| Color | `purple` | 174 | 0.816 | 0.971 | 0.983 | 0.971 | 0.948 |
| Color | `red` | 138 | 0.855 | 0.993 | 0.978 | 0.993 | 0.978 |
| Color | `yellow` | 174 | 0.828 | 0.971 | 0.966 | 0.983 | 0.948 |
| Object | `ball` | 333 | 0.850 | 0.973 | 0.967 | 0.976 | 0.952 |
| Object | `box` | 249 | 0.807 | 0.996 | 1.000 | 0.996 | 0.984 |
| Object | `key` | 318 | 0.783 | 0.962 | 0.953 | 0.969 | 0.947 |

## 5. Targeted Diagnostic Probes

- **Probe 1 (Language responsiveness):** Hold `(image, direction)` fixed on 183 test states containing alternative candidate objects (`138` same-type different-color pairs, `59` same-color different-type pairs) and swap target words. Action flip rates measure **responsiveness, not correctness**.
- **Navigation-information check:** Component B preserves raw `H` at concatenation (`[H; M]`), tested empirically on detour case `4501` (`ABC 3/3`, `AB 2/3` on `4090`, vs multiplicative `A 1/3`); preservation at the concat boundary does not guarantee downstream navigation success.
- **Relation contribution check:** Comparing `AB` vs `ABC` directly tests Component C; non-monotonic / negative OOD deltas are reported candidly above.

| Method | Color-swap flip rate (`n=138`) | Type-swap flip rate (`n=59`) |
|---|---:|---:|
| BC30 | 0.051 ± 0.027 | 0.226 ± 0.049 |
| ABC: Map + RelBias | 0.297 ± 0.010 | 0.356 ± 0.014 |
| A: Spatial-Softmax | 0.295 ± 0.007 | 0.367 ± 0.016 |
| AB: Map-Inject | 0.285 ± 0.007 | 0.333 ± 0.021 |
| FiLM | 0.268 ± 0.021 | 0.299 ± 0.029 |

**Supplementary feature-geometry note:** Unified 5-model `t=0` feature-geometry measurements (`134 S6N3` / `108 S8N6` scenes) are stored in `reports/b6_georel_extra_probes.json#/probe2_feature_geometry_all5` (and AB/ABC copies in `b6_georel_results.json#/probe2_feature_geometry`). **Scientific boundaries:** (1) `h_mod` L2 norm ratios have fundamentally different semantics across multiplicative (`M ⊙ H` in `A`, `(1+Δγ)⊙H+Δβ` in `FiLM`) vs concatenated (`[H; M]` in `AB`/`ABC`) representations and **must never be ranked cross-operator** as a universal grounding score; (2) do not mix numbers across `eval_georel.py` and the older `b2_attn/probe_feature_mechanics.py` (which uses 150 multi-turn scenes and `bg = empty` only); (3) 2D relative position bias in C shares offset biases across grid locations but **does not imply strict translation equivariance** of the entire finite-view policy with `Flatten`.

## 6. Evidence, Figures & Provenance

- **Core & extended JSONs:** `reports/b6_georel_results.json` (canonical 5-model evaluation + AB/ABC probes), `reports/b6_georel_scaling.json` (`10/20/50/100%` 5-model curves), `reports/b6_georel_extra_probes.json` (5-model Probe 1 & unified Probe 2, all 10 cases, deep-dive failure traces, pooled per-mission breakdown, `4090` vs `ai-precog-machine13` reproduction), `reports/b6_georel_episodes.json` (compact per-episode trajectories).
- **300-DPI figures & vector schematic (`reports/figures/b6_georel_unified/`):** `b6_attention_comparison.png`, `b6_scaling_curves.png`, `b6_learning_curves.png`, `b6_abc_architecture.svg` / `.png`.
- **Demo video:** `videos/demo_abc_mainline.gif` (`39.6 s`, `149` frames, side-by-side unseen rollouts on `4502 / 4501 / 4516 / 4568` with verified `[solved/3]` counts including `BC30 1/3` on `4568`); baseline-only archive in `videos/demo_all.gif` (`49 s`).
- **Frozen baselines & controls:** `reports/baseline_report.md`, `reports/baseline_eval.json`, `reports/s7n4_transfer.json`, `reports/b2_attn_v2_{eval,f020_eval,failures,probe,scaling}.json`, `reports/b5_data_eff_{eval,s7n4}.json`.
- **Run provenance & archives:** All 24 `runs/b6_georel_*` checkpoints on `4090` (`hkust-ESC8000A-E11`, Python `3.12.14`, Torch `2.15.0+cpu`, MiniGrid `3.2.0`, Gymnasium `1.4.0`) share `dataset_sha256=a57bdcd107d1...` and clean `git_commit=2db3a85...`. Prior historical `ai-precog-machine13` (`Python 3.12.3`, `git_commit=unknown`) measurements remain documented for auditability. Sealed prior mainlines: `archive/film-mainline` (`v1.0-film-archive` @ `30bcb35`) and `archive/attn-v2-mainline` (`v2.0-attn-v2-archive` @ `2e143d6`).
- **Narrative specification:** `docs/ATTENTION_STORY.md` (note: archived `presentation/` slides & untracked `FINAL_REPORT_*` drafts predate the ABC mainline and require rebuilding before final presentation/report export).
