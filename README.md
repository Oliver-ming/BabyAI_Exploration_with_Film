# BabyAI Grounded Language Imitation: Single-Frame ABC Attention Fusion

[![AIAA 4220](https://img.shields.io/badge/Course-AIAA%204220%20Embodied%20AI-112B5C)](#)
[![Track 2](https://img.shields.io/badge/Track%202-BabyAI%20GoToLocal-0F766E)](#)
[![Mainline](https://img.shields.io/badge/Mainline-ABC%20Attention%20Fusion-7C3AED)](#primary-modification-single-frame-abc-attention-fusion)
[![Archives](https://img.shields.io/badge/Archives-v1.0--film%20%7C%20v2.0--attn--v2-475569)](#repository-branches--archival-structure)

A controlled, mechanistic study of **cross-modal fusion** for grounded language imitation learning in MiniGrid / BabyAI (`BabyAI-GoToLocalS6N3-v0`), following the AIAA 4220 Project 3 Track 2 protocol (`≤ 5,000` expert episodes, `≤ 30` epochs, `n = 3` initialization seeds `{0, 1, 2}`, checkpoint selected strictly by `val_action_acc`, closed-loop evaluation on `300` unseen seeds per benchmark, population SD `ddof=0`).

- **One Primary Comparison (Handbook §3.2):** Controlled 30-epoch late-concat baseline **`BC30`** (`223,071` params) vs single-frame **`ABC` Attention Fusion** (`s3_map1h_relbias`, `230,436` params, `+7,365`, all weights trained end-to-end).
- **Supporting Controls & Component Ablations:** **`AB`** (`s2_map1h`, `225,471` params, leave-one-component-out `ABC − C`), **`A`** (`spatial_softmax_attn`, `225,183` params, multiplicative fusion ablation), and **`FiLM`** (`film_nwd`, `225,183` params, strong alternative channel-conditioning control).

<p align="center">
  <img src="videos/demo_abc_mainline.gif" alt="ABC mainline side-by-side closed-loop rollout demo: BC30 vs FiLM vs AB vs ABC (39.6 s)" width="820"/>
</p>
<p align="center">
  <em>Deterministic unseen-seed rollouts on <code>4090</code> checkpoints (<code>videos/demo_abc_mainline.gif</code>, 39.6 s, 149 frames): <b>4502</b> crowded distractors (BC30 0/3, FiLM 0/3 → AB 3/3, ABC 3/3 in 7 steps) · <b>4501</b> obstacle detour (BC30 1/3, A 1/3 → ABC 3/3 in 8 steps, AB 2/3) · <b>4516</b> same-color distractor (BC30 0/3 → ABC 3/3 in 8 steps, AB 2/3) · <b>4568</b> behind-back 7×7 blind spot (BC30 1/3 [seed 1, 3 steps], FiLM/A/AB/ABC 0/3).</em>
</p>

---

## Quick Navigation (Documentation, Data & Deliverables)

| Artifact | Path | Scope & Status |
|---|---|---|
| **Focused ABC Study Summary** | [`reports/b6_georel_summary.md`](reports/b6_georel_summary.md) | Complete 5-model tables, `10/20/50/100%` scaling, 10-case audit, per-mission breakdown, Probe 1 & cross-host provenance |
| **ABC Mainline Narrative & Red Lines** | [`docs/ATTENTION_STORY.md`](docs/ATTENTION_STORY.md) | Research scope, 9-slide / 6-page outline, 3 diagnostic questions, scientific-rigor boundaries |
| **ABC Implementation & Scripts** | [`branches/b6_georel_unified/`](branches/b6_georel_unified/) | `georel_net.py`, `train_georel.py`, `eval_georel.py`, `eval_scaling_and_probes.py`, `make_summary.py`, `run_attention_all.sh` |
| **Raw Machine-Readable JSONs** | [`reports/b6_georel_results.json`](reports/b6_georel_results.json) · [`b6_georel_scaling.json`](reports/b6_georel_scaling.json) · [`b6_georel_extra_probes.json`](reports/b6_georel_extra_probes.json) | Canonical `4090` 5-model benchmark, 4-point scaling, unified probes, all 10 cases, `4090` vs `ai-precog-machine13` audit |
| **Handbook Compliance & Submission** | [`docs/HANDBOOK_COMPLIANCE.md`](docs/HANDBOOK_COMPLIANCE.md) · [`docs/SUBMISSION.md`](docs/SUBMISSION.md) | Line-by-line mapping to AIAA 4220 Handbook §2/§3.2/§5/§6/§7 and disclosed deviations |
| **10-Case Trajectory Analysis** | [`docs/CASE_ANALYSIS.md`](docs/CASE_ANALYSIS.md) | Step-by-step analysis across all 10 diagnostic test seeds (`BC30 / FiLM / A / AB / ABC`) |
| **Hardware, Software & AI Disclosure** | [`docs/environment.md`](docs/environment.md) · [`docs/AI_USAGE.md`](docs/AI_USAGE.md) | Dual-server provenance (`4090` + `ai-precog-machine13`), locked versions, honest AI-use log |
| **All Research Branches Overview** | [`branches/README.md`](branches/README.md) | Frozen contract + `b6_georel_unified` (primary), `b2_film`, `b2_attn`, `b1`, `b3`, `b4`, `b5` |
| **Final ABC Presentation Deck** | [`presentation/`](presentation/) (`AIAA4220_Project3_Presentation.{pptx,pdf}`) | Finalized **18-slide** merged ABC Attention Fusion deck: 11 core slides + Q&A divider + 6 technical backup slides (`B1–B6`), 10 min (`8 min` talk + `2 min` Q&A), 3 speakers, SHA-256 `dc0b9da2...` / `4bfa3c74...` |
| **Written Technical Report (EN, 7 pp)** | [`scripts/make_report_figures.py`](scripts/make_report_figures.py) · [`scripts/build_abc_report.py`](scripts/build_abc_report.py) · [`reports/figures/final_report/`](reports/figures/final_report/) | Builds `.gitignore`-excluded `reports/FINAL_REPORT_EN.md` & `reports/AIAA4220_Project3_Report_EN.{docx,pdf}` (**7 pages**: Pages 1–6 Main+Refs + Page 7 Appendix A, 5 300-DPI figures, audited 100% `4090` JSON parity) |

---

## Repository Branches & Archival Structure

| Branch / Tag | Commit | Status | Contents |
|---|---|---|---|
| **`main`** | *Active* | **Active Mainline (`ABC`)** | Single-frame **ABC Attention Fusion** (`branches/b6_georel_unified/`), complete 24-run `4090` reproduction (`10/20/50/100%` scaling), unified 5-model probes, 10-case audit, `videos/demo_abc_mainline.gif`, 300-DPI figures + SVG schematic, harmonized docs. |
| **`archive/attn-v2-mainline`** / tag **`v2.0-attn-v2-archive`** | `2e143d6` | **Sealed Archive** | Preserved snapshot of the 14-model Attention v1+v2 exploration (`branches/b2_attn/`) and v2 presentation deck. |
| **`archive/film-mainline`** / tag **`v1.0-film-archive`** | `30bcb35` | **Sealed Archive** | Preserved snapshot of the earlier Channel FiLM mainline (`branches/b2_film/`) and FiLM report/presentation assets. |

---

## Primary Modification: Single-Frame ABC Attention Fusion

<p align="center">
  <img src="reports/figures/b6_georel_unified/b6_abc_architecture.png" alt="Single-Frame ABC Attention Fusion Pipeline" width="880"/>
</p>

In the frozen `BCNet` baseline (`223,071` params), the visual CNN (`ObjEmb(11→8) → Conv1(24→32) → Conv2(32→32)`) processes the `7×7×3` symbolic observation without mission input; the `32`-dim language embedding meets vision only after `Flatten(1568)` in `Linear(1604→128)`. Empirically, late concatenation suffers heavy attribute/distractor errors (`38.3 / 300` heuristic grounding failures, `0.051` color-swap flip rate, `S6N3 = 0.814`).

**ABC (`GeoRelBCNet`, `s3_map1h_relbias`, `230,436` params)** introduces early spatial-relational fusion between `ReLU(Conv1)` and `Flatten` while keeping the visual/language stems, policy head, dataset, optimizer (`Adam lr=1e-3, wd=0`), 30-epoch schedule, and `val_action_acc` selection identical (all weights remain trainable):

1. **Component A — 1-Head Spatial Pointer (`SpatialPointer1H`, `+2,112` params):** Computes a normalized language-conditioned spatial attention map `M = 49 · softmax_49(⟨W_q ℓ, Conv1×1(H)⟩ / √32) ∈ ℝ^{1×7×7}`, matching `GoToLocal`'s single-target retrieval structure with minimal degrees of freedom.
2. **Component B — Raw-Feature Map Concatenation (`[H; M] → Conv2(33→32)`, `+288` params):** Rather than multiplicatively gating `H` (as in `A: M ⊙ H`, which can attenuate non-target obstacles), `B` concatenates uncorrupted `H` with `M` into `Conv2(33→32)` (`AB = 225,471` params). Preserving `H` at the concatenation boundary enables downstream layers to access obstacle geometry, though preservation alone does not guarantee detour success.
3. **Component C — 4-Head 2D Relative-Bias Self-Attention (`RelBiasRelationalBlock`, `+4,965` params):** Applies `LayerNorm` and `49×49` 4-head self-attention with a learned `13×13` 2D relative offset bias `B[h, Δy, Δx]` and zero-initialized residual scale `α_rel` (`H_out = H_2 + α_rel · OutProj`). Sharing offset biases across grid pairs enables non-local spatial interaction across the `7×7` view, but **does not imply strict translation equivariance** of the finite-view policy with `Flatten`.

---

## Core Results (`4090` Reproducible Checkpoints · `n = 3` Seeds · `ddof = 0`)

### 1. Primary Comparison (`BC30` vs `ABC`) & Original Baseline Anchor

*Protocol disclosure (Handbook §5):* The original frozen baseline (`runs/baseline_seed*`) used `patience=5` early stopping and stopped prematurely on seeds 1–2 (`S6N3 = 0.747 ± 0.093`). Removing early stopping (full 30 epochs, checkpoint selected strictly by `val_action_acc`) defines the fair baseline `BC30` (`0.814 ± 0.045`). Baseline sanity checks (`reports/baseline_eval.json`): `always_forward` (`56.4%` train action share) scores only `0.060` closed-loop Success; `uniform_random` scores `0.543`.

| Method | Params | `S6N3` Success | Mean Return | Median Len (steps) | `Val Acc` | `S7N4` (OOD) | `S8N6` (OOD) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original Baseline (`patience=5`, frozen) | 223,071 | 0.747 ± 0.093 | 0.656 ± 0.084 | 4.000 ± 0.000 | 0.843 ± 0.033 | 0.674 ± 0.082 | — |
| `BC30` (Controlled Baseline) | 223,071 | 0.814 ± 0.045 | 0.723 ± 0.037 | 4.000 ± 0.000 | 0.873 ± 0.013 | 0.697 ± 0.056 | 0.490 ± 0.019 |
| **`ABC: Map + RelBias` (Primary)** | **230,436** | **0.976 ± 0.004** | **0.887 ± 0.004** | **3.000 ± 0.000** | **0.984 ± 0.003** | **0.943 ± 0.026** | **0.813 ± 0.014** |

- **Paired gain `ABC − BC30` on `S6N3`:** **`+0.161 ± 0.044`** (`3/3` seeds positive: `0.877→0.977`, `0.797→0.980`, `0.770→0.970`), `S7N4 +24.67 pp`, `S8N6 +32.33 pp`, zero extra expert episodes.
- **Cross-host reproducibility:** Historical `ai-precog-machine13` (`2db3a85`) obtained `ABC S6N3 = 0.974 ± 0.002`, `S7N4 = 0.944 ± 0.009`, `S8N6 = 0.814 ± 0.009` (`4090 − machine13`: `+0.11 / -0.11 / -0.11 pp`, identical dataset `SHA256: a57bdcd107d1...`; full comparison in [`reports/b6_georel_summary.md`](reports/b6_georel_summary.md#23-cross-host-reproduction-verification-4090-vs-historical-ai-precog-machine13--2db3a85)).

### 2. Component Ablations, Alternative Control & 4-Point Scaling (`10%–100%`)

| Method | Role | Params | `S6N3` (100%) | `S7N4` (100%) | `S8N6` (100%) | `10%` S6 / S7 | `20%` S6 / S7 | `50%` S6 / S7 | Fails /300 (`Grd+Cov`) | Probe 1 Color / Type |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BC30` | Baseline | 223,071 | 0.814 ± 0.045 | 0.697 ± 0.056 | 0.490 ± 0.019 | 0.722 / 0.564 | 0.742 / 0.627 | 0.751 / 0.634 | 55.7 (`38.3+17.3`) | 0.051 / 0.226 |
| **`ABC`** | **Primary** | **230,436** | **0.976 ± 0.004** | **0.943 ± 0.026** | **0.813 ± 0.014** | **0.812 / 0.710** | **0.882 / 0.802** | **0.968 / 0.891** | **7.3 (`1.7+5.7`)** | **0.297 / 0.356** |
| `A` | Multiplicative ablation | 225,183 | 0.971 ± 0.003 | 0.964 ± 0.010 | 0.887 ± 0.018 | 0.802 / 0.732 | 0.898 / 0.854 | 0.958 / 0.911 | 8.7 (`3.7+5.0`) | 0.295 / 0.367 |
| `AB` | Remove C (`ABC − C`) | 225,471 | 0.979 ± 0.003 | 0.949 ± 0.028 | 0.853 ± 0.050 | 0.802 / 0.740 | 0.883 / 0.853 | 0.970 / 0.934 | 6.3 (`2.0+4.3`) | 0.285 / 0.333 |
| `FiLM` | Alternative control | 225,183 | 0.959 ± 0.006 | 0.900 ± 0.021 | 0.738 ± 0.031 | 0.733 / 0.633 | 0.814 / 0.750 | 0.929 / 0.873 | 12.3 (`6.3+6.0`) | 0.268 / 0.299 |

**Honest Interpretation & Limitations:**
- **A+B drives the primary improvement over `BC30`:** Both `AB` (`0.979`) and `ABC` (`0.976`) lift `S6N3` by `~+16 pp`, cut heuristic grounding failures by `~95%`, reach `~0.80–0.81` at just `10%` data (`450` episodes, nearly matching `100%` `BC30`), and exceed `100%` `FiLM` (`0.959`) already at `50%` data (`AB 0.970`, `ABC 0.968`).
- **Calibrated `AB vs ABC` tradeoff (no monotonic overclaim):** Isolating Component **C** (`ABC − AB` on `4090`) yields `S6N3 -0.33 pp`, `S7N4 -0.56 pp`, `S8N6 -4.00 pp`, and `-3.0` to `-5.1 pp` on low-data `S7N4` (consistent with `ai-precog-machine13` where `ABC − AB` was `S6N3 +0.00 pp`, `S7N4 -1.56 pp`, `S8N6 -1.44 pp`). While `ABC` attains the highest `val_action_acc` (`0.984`), lowest grounding errors (`1.667/300`), highest Probe 1 color-swap flip (`0.297`), and `3/3` on `4501` & `4516` (`4090`), Component **C** is **not** proven necessary for closed-loop success and trades OOD/low-data generalization for extra relational capacity (`+4,965` params). With `n = 3` seeds, small differences are not claimed statistically significant.
- **Fair control positioning:** `FiLM` (`0.959` S6N3, `0.900` S7N4) is a strong alternative channel-conditioning control (`+14.4 pp` over `BC30`), not a failed baseline.
- **Diagnostic boundaries:** Probe 1 action flips measure responsiveness rather than correctness. Supplementary feature-geometry norms (`b6_georel_extra_probes.json#/probe2_feature_geometry_all5`) are **never** ranked across multiplicative (`A`, `FiLM`) vs concatenated (`[H; M]` in `AB`/`ABC`) operators. On behind-back blind-spot `seed 4568`, `BC30` solves `1/3` (`seed 1`, 3 steps) while `FiLM/A/AB/ABC` score `0/3`, marking a partial-observability boundary without claiming universal single-frame impossibility.

---

## Visual Evidence (300 DPI)

### 1. 5-Model Controlled Benchmark, Probe 1 Responsiveness & Heuristic Failure Taxonomy
![ABC Benchmark, Probe 1 and Failures](reports/figures/b6_georel_unified/b6_attention_comparison.png)

### 2. 4-Point Step-Matched Data Efficiency (`10% / 20% / 50% / 100%` on `S6N3` & `S7N4`)
![4-Point Step-Matched Scaling Curves](reports/figures/b6_georel_unified/b6_scaling_curves.png)

### 3. 3-Seed Training & Validation Dynamics (30 Epochs, All 5 Models)
![3-Seed Learning Curves](reports/figures/b6_georel_unified/b6_learning_curves.png)

---

## Reproducing the ABC Mainline & Frozen Baseline

All experiments use deterministic single-threaded CPU execution (`OMP_NUM_THREADS=1`, Python `3.12.14`, PyTorch `2.15.0+cpu`, MiniGrid `3.2.0`, Gymnasium `1.4.0`; locked in [`requirements-lock.txt`](requirements-lock.txt)):

```bash
# 0. Activate locked environment & headless SDL
source env_embodied/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy

# 1. (Optional) Regenerate frozen 5,000-episode expert dataset (leak-free split)
python src/gen_expert.py --seed-set all

# 2. (Optional) Reproduce frozen early-stopped baseline & baseline figures
bash run_baseline.sh

# 3. Train & evaluate all 24 AB/ABC runs (10/20/50/100% x 3 seeds), 4-point scaling & 5-model probes
bash branches/b6_georel_unified/run_attention_all.sh

# 4. Regenerate focused markdown summary & all 300-DPI figures + SVG schematic (no simulator needed)
python branches/b6_georel_unified/make_summary.py

# 5. (Optional) Re-render the 39.6 s side-by-side ABC demo GIF
python branches/b6_georel_unified/render_demo_abc.py

# 6. Validate result schema integrity
python -c "import json, sys; sys.path.insert(0, 'branches/b6_georel_unified'); import study; study.validate_results(json.load(open('reports/b6_georel_results.json'))); print('VALIDATE_OK')"

# 7. (Optional) Regenerate 5 publication-grade report figures & 7-page EN DOCX/PDF report (zero edits to env_embodied)
OMP_NUM_THREADS=1 SDL_VIDEODRIVER=dummy env_embodied/bin/python scripts/make_report_figures.py
uv run --no-project --with python-docx python3 scripts/build_abc_report.py
```

*(Archived helper script `run_film_main.sh` reproduces the earlier `v1.0-film-archive` FiLM control branch.)*

---

## Key Repository Layout

```text
p3-babyai/
├── src/                                # Frozen baseline (BCNet, gen_expert.py, eval_closed_loop.py, render_episodes.py)
├── branches/
│   ├── b6_georel_unified/              # ★ Primary Modification: ABC (s3_map1h_relbias) & AB (s2_map1h) + 4-pt scaling + probes
│   ├── b2_attn/                        # Archived v1+v2 Attention exploration (includes frozen A: spatial_softmax_attn)
│   ├── b2_film/                        # Alternative fusion control (FiLM) & counterfactual probe utilities
│   ├── b1_langenc/                     # Auxiliary: language encoder controls (GRU / Transformer / DAN / PosMLP)
│   ├── b3_dagger/                      # Auxiliary: BC30 early-stop diagnosis & orthogonal DAgger-lite
│   ├── b4_curriculum/                  # Auxiliary: curriculum pacing & multi-scale spectrum
│   └── b5_data_eff/                    # Auxiliary: step-matched BC/FiLM scaling & D4 equivariance
├── docs/                               # ATTENTION_STORY.md, HANDBOOK_COMPLIANCE.md, SUBMISSION.md, CASE_ANALYSIS.md, environment.md, AI_USAGE.md
├── reports/
│   ├── b6_georel_summary.md            # Focused ABC summary report (auto-generated by make_summary.py)
│   ├── b6_georel_{results,scaling,extra_probes,episodes}.json
│   ├── figures/b6_georel_unified/      # 300-DPI PNGs + vector SVG architecture diagram
│   └── figures/final_report/           # 5 publication-grade 300-DPI figures for the 7-page EN report (fig1..fig5)
├── scripts/                            # make_report_figures.py & build_abc_report.py (builds local .gitignore-excluded DOCX/PDF report)
├── videos/
│   ├── demo_abc_mainline.gif           # 39.6 s (149 frames) ABC mainline closed-loop rollout video
│   └── demo_all.gif                    # 49 s frozen baseline-only archive video
├── runs/                               # Traceable config.json, history.json, vocab.json for every run
└── presentation/                       # Finalized 18-slide ABC presentation deck (AIAA4220_Project3_Presentation.{pptx,pdf})
```
