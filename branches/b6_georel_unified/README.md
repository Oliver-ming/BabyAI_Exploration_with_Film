# Focused ABC Attention Fusion Implementation (`branches/b6_georel_unified/`)

Primary method: **`s3_map1h_relbias` (ABC)** (`230,436` params: A 1-head spatial pointer + B raw-feature/map concat `[H; M] → Conv2` + C 4-head 2D relative-bias self-attention with zero-init `rel_scale`).
Direct component ablation: **`s2_map1h` (AB)** (`225,471` params, removing C).
Supporting controls reuse frozen implementations: **`A` (`spatial_softmax_attn`)** in `branches/b2_attn/`, **`FiLM` (`film_nwd`)** in `branches/b2_film/`, and **`BC30`** baseline.

## Files

- `georel_net.py`: checkpoint-compatible `SpatialPointer1H` (1-head), `RelBiasRelationalBlock` (4-head, `13×13` 2D relative offset bias, zero-init `rel_scale`), and `GeoRelBCNet`.
- `train_georel.py`: deterministic single-threaded trainer (`OMP_NUM_THREADS=1`), CLI validation, dataset/source SHA256 and `git_commit` provenance.
- `run_attention_all.sh`: runs all 24 AB/ABC trainings (`10% / 20% / 50% / 100%` × 2 variants × 3 seeds, step-matched on sub-fractions), core evaluation, 4-point scaling, and unified 5-model probes.
- `eval_georel.py`: evaluates complete runs (`S6N3 / S7N4 / S8N6`, `f020`, heuristic failures, Probes 1–2); writes canonical `reports/b6_georel_results.json` and compact per-episode `reports/b6_georel_episodes.json`.
- `eval_scaling_and_probes.py`: builds 4-point step-matched scaling (`reports/b6_georel_scaling.json`) and unified 5-model Probe 1, unified Probe 2, all 10 diagnostic cases, pooled per-mission breakdown, and `4090` vs `ai-precog-machine13` cross-host audit (`reports/b6_georel_extra_probes.json`).
- `study.py`: five-model schema, frozen-reference adapters, and strict `validate_results()` checks.
- `make_summary.py`: deterministic no-simulator renderer generating `reports/b6_georel_summary.md` and 300-DPI figures + vector SVG in `reports/figures/b6_georel_unified/` (`b6_attention_comparison.png`, `b6_scaling_curves.png`, `b6_learning_curves.png`, `b6_abc_architecture.{svg,png}`).
- `render_demo_abc.py`: renders the 39.6 s (149-frame) side-by-side closed-loop rollout video `videos/demo_abc_mainline.gif`.

No GRU or residual parallel route is exposed here. The directory name `b6_georel_unified` is preserved for checkpoint/run path compatibility. See `../../docs/ATTENTION_STORY.md` and `../../reports/b6_georel_summary.md`.
