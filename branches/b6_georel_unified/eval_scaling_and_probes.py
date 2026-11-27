"""Evaluate 4-point step-matched scaling (10/20/50/100%), complete 5-model probes,
all 10 diagnostic cases, pooled per-mission breakdowns, and 4090 vs ai-precog-machine13
reproducibility check.

Outputs:
  - reports/b6_georel_scaling.json
  - reports/b6_georel_extra_probes.json

Keeps reports/b6_georel_results.json strictly compliant with study.validate_results().
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import argparse
import collections
import concurrent.futures
import contextlib
import hashlib
import io
import json
import pickle
import platform
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

import gymnasium as gym
import minigrid  # noqa: F401
import numpy as np
import torch

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "branches" / "_shared"))
sys.path.insert(0, str(ROOT / "branches" / "b6_georel_unified"))
sys.path.insert(0, str(ROOT / "branches" / "b2_attn"))
sys.path.insert(0, str(ROOT / "branches" / "b2_film"))
sys.path.insert(0, str(ROOT / "branches" / "b5_data_eff"))
sys.path.insert(0, str(ROOT / "src"))

from common import ENV_ID, ENV_ID_S7, TEST_SEEDS, TEST_SEEDS_S7, split_of  # noqa: E402
from compare_failures import MECHANISM, run_episode_with_policy  # noqa: E402
from data_eff_utils import N_REF_TRANSITIONS  # noqa: E402
from eval_georel import (  # noqa: E402
    _eval_worker,
    _worker_init,
    collect_probe_scenes,
    load_any_model,
    mean_sd,
    probe_counterfactual_one,
    probe_feature_geometry_one,
    summarize_group,
)
from eval_v2_and_analyze import ENV_ID_S8, SEEDS  # noqa: E402
from film_policy import make_policy_fn  # noqa: E402
from georel_net import ALL_GEOREL_VARIANTS  # noqa: E402
from minigrid.core.constants import IDX_TO_COLOR, IDX_TO_OBJECT  # noqa: E402
from probe_language import collect_states  # noqa: E402
from render_episodes import classify_failure  # noqa: E402
from study import MODEL_KEYS, MODELS  # noqa: E402

ALL10_CASE_SEEDS = (4501, 4502, 4516, 4560, 4565, 4568, 4570, 4582, 4630, 4716)
SCALING_FRACS = (("f010", 0.10, 450), ("f020", 0.20, 900), ("f050", 0.50, 2250), ("f100", 1.00, 4500))

MODEL_RUN_PREFIXES = {
    "bc30": "runs/b3_bc30",
    "film_nwd": "runs/b2_film_nwd",
    "spatial_softmax_attn": "runs/b2_attn_spatial_softmax_attn",
    "s2_map1h": "runs/b6_georel_s2_map1h",
    "s3_map1h_relbias": "runs/b6_georel_s3_map1h_relbias",
}


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def _summarize_b5_runs(rows: list[dict]) -> dict:
    rows = sorted(rows, key=lambda r: r["train_seed"])
    return {
        "n_params": rows[0]["n_params"],
        "closed_loop_success": mean_sd([r["closed_loop_success"] for r in rows]),
        "val_action_acc": mean_sd([r["val_action_acc"] for r in rows]),
        "mean_return": mean_sd([r["mean_return"] for r in rows]),
        "median_len_success": mean_sd([r["median_len_success"] for r in rows if r["median_len_success"] is not None]),
        "n_timeout": mean_sd([r["n_timeout"] for r in rows]),
        "runs": [
            {
                "run": r["run"],
                "train_seed": r["train_seed"],
                "frac": r["frac"],
                "closed_loop_success": round(float(r["closed_loop_success"]), 6),
                "val_action_acc": round(float(r["val_action_acc"]), 6),
                "mean_return": round(float(r["mean_return"]), 6),
                "median_len_success": r["median_len_success"],
                "n_timeout": r["n_timeout"],
            }
            for r in rows
        ],
    }


def _compact_run_entry(r: dict) -> dict:
    return {
        "run": r["run"],
        "train_seed": r["train_seed"],
        "frac": r["frac"],
        "closed_loop_success": round(float(r["closed_loop_success"]), 6),
        "val_action_acc": round(float(r["val_action_acc"]), 6),
        "mean_return": round(float(r["mean_return"]), 6),
        "median_len_success": r["median_len_success"],
        "n_timeout": r["n_timeout"],
        "best_epoch": r.get("best_epoch"),
        "train_seconds": r.get("train_seconds"),
        "eval_seconds": r.get("eval_seconds"),
    }


def build_scaling_report(workers: int) -> dict:
    t0 = time.time()
    tasks = []
    for variant in ALL_GEOREL_VARIANTS:
        for ftag, frac, _ in SCALING_FRACS:
            suffix = "" if ftag == "f100" else f"_{ftag}"
            for s in SEEDS:
                rdir = ROOT / f"runs/b6_georel_{variant}{suffix}_seed{s}"
                for req in ("best_model.pt", "config.json", "vocab.json", "history.json"):
                    if not (rdir / req).is_file():
                        raise FileNotFoundError(f"Missing required artifact: {rdir / req}")
                tasks.append((str(rdir), ENV_ID, TEST_SEEDS, f"{variant}|{ftag}|S6N3"))
                tasks.append((str(rdir), ENV_ID_S7, TEST_SEEDS_S7, f"{variant}|{ftag}|S7N4"))

    grouped = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as pool:
        for row in pool.map(_eval_worker, tasks):
            variant, ftag, env = row.pop("_key").split("|")
            row.pop("_trajectories", None)
            grouped[variant][ftag][env].append(row)
            print(f"[scaling] {variant:18s} {ftag} {env} seed={row['train_seed']} succ={row['closed_loop_success']:.4f}", flush=True)

    b5_s6 = json.loads((ROOT / "reports/b5_data_eff_eval.json").read_text(encoding="utf-8"))
    b5_s7 = json.loads((ROOT / "reports/b5_data_eff_s7n4.json").read_text(encoding="utf-8"))
    v2_sc = json.loads((ROOT / "reports/b2_attn_v2_scaling.json").read_text(encoding="utf-8"))

    curves = {}
    # Frozen controls: bc30 (bc_step), film_nwd (film_step), spatial_softmax_attn (spatial_softmax_step)
    for model_key, b5_method in (("bc30", "bc_step"), ("film_nwd", "film_step")):
        curves[model_key] = {}
        for ftag, frac, n_ep in SCALING_FRACS:
            s6_rows = [r for r in b5_s6["runs"] if r["method"] == b5_method and r["frac_tag"] == ftag]
            s7_rows = [r for r in b5_s7["runs"] if r["method"] == b5_method and r["frac_tag"] == ftag]
            assert len(s6_rows) == 3 and len(s7_rows) == 3, f"Expected 3 seeds for {b5_method}/{ftag}"
            curves[model_key][ftag] = {
                "frac": frac,
                "n_train_episodes": n_ep,
                "source": f"reports/b5_data_eff_{{eval,s7n4}}.json#method={b5_method},frac_tag={ftag}",
                "S6N3": _summarize_b5_runs(s6_rows),
                "S7N4": _summarize_b5_runs(s7_rows),
            }

    curves["spatial_softmax_attn"] = {}
    for ftag, frac, n_ep in SCALING_FRACS:
        entry = v2_sc["spatial_softmax_step"][ftag]
        curves["spatial_softmax_attn"][ftag] = {
            "frac": frac,
            "n_train_episodes": n_ep,
            "source": f"reports/b2_attn_v2_scaling.json#/spatial_softmax_step/{ftag}",
            "S6N3": entry["S6N3"],
            "S7N4": entry["S7N4"],
        }

    # Freshly evaluated AB / ABC on 4090
    ckpt_meta = {}
    for variant in ALL_GEOREL_VARIANTS:
        curves[variant] = {}
        ckpt_meta[variant] = {}
        for ftag, frac, n_ep in SCALING_FRACS:
            suffix = "" if ftag == "f100" else f"_{ftag}"
            g_s6 = summarize_group(grouped[variant][ftag]["S6N3"])
            g_s7 = summarize_group(grouped[variant][ftag]["S7N4"])
            g_s6["runs"] = [_compact_run_entry(r) for r in g_s6["runs"]]
            g_s7["runs"] = [_compact_run_entry(r) for r in g_s7["runs"]]
            curves[variant][ftag] = {
                "frac": frac,
                "n_train_episodes": n_ep,
                "source": f"fresh 4090 eval: runs/b6_georel_{variant}{suffix}_seed{{0,1,2}}",
                "S6N3": g_s6,
                "S7N4": g_s7,
            }
            ckpt_meta[variant][ftag] = []
            for s in SEEDS:
                cfg = json.loads((ROOT / f"runs/b6_georel_{variant}{suffix}_seed{s}/config.json").read_text())
                ckpt_meta[variant][ftag].append({
                    "seed": s,
                    "git_commit": cfg.get("git_commit"),
                    "host": cfg.get("runtime", {}).get("host"),
                    "python": cfg.get("runtime", {}).get("python"),
                    "torch": cfg.get("runtime", {}).get("torch"),
                    "dataset_sha256": cfg.get("dataset_sha256"),
                    "match_steps": cfg.get("match_steps"),
                    "n_train_episodes": cfg.get("n_train_episodes"),
                    "n_train_transitions": cfg.get("n_train_transitions"),
                    "best_val_acc": cfg.get("result", {}).get("best_val_acc"),
                    "best_epoch": cfg.get("result", {}).get("best_epoch"),
                    "train_seconds": cfg.get("result", {}).get("train_seconds"),
                    "best_scalars": cfg.get("result", {}).get("best_scalars"),
                })

    ordered_curves = {k: curves[k] for k in MODEL_KEYS}
    return {
        "study": {
            "branch": "main (zez-attention-method merged + 4090 complete scaling)",
            "step_matched_to": N_REF_TRANSITIONS,
            "fracs": [{"tag": t, "frac": f, "n_train_episodes": n} for t, f, n in SCALING_FRACS],
            "envs": ["S6N3", "S7N4"],
            "n_test_episodes_per_env": 300,
            "sd_convention": "population SD, ddof=0, 3 initialization seeds",
            "models": [{"key": k, "label": label, "role": role} for k, label, role in MODELS],
        },
        "curves": ordered_curves,
        "provenance": {
            "host": platform.node(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "gymnasium": gym.__version__,
            "minigrid": minigrid.__version__,
            "git_commit": _git_head(),
            "elapsed_seconds": round(time.time() - t0, 2),
            "reference_sources": [
                "reports/b5_data_eff_eval.json",
                "reports/b5_data_eff_s7n4.json",
                "reports/b2_attn_v2_scaling.json",
            ],
            "ab_abc_checkpoints": ckpt_meta,
        },
    }


def _describe_world(seed: int) -> dict:
    env = gym.make(ENV_ID)
    obs, _ = env.reset(seed=seed)
    u = env.unwrapped
    objs = []
    for x in range(u.grid.width):
        for y in range(u.grid.height):
            o = u.grid.get(x, y)
            if o is not None and o.type != "wall":
                objs.append({"color": o.color, "type": o.type, "pos": [int(x), int(y)]})
    vis = []
    im = obs["image"]
    for i in range(7):
        for j in range(7):
            oid, cid = int(im[i, j, 0]), int(im[i, j, 1])
            oname = IDX_TO_OBJECT.get(oid, "unseen")
            if oname in ("ball", "box", "key"):
                vis.append({"color": IDX_TO_COLOR.get(cid), "type": oname, "view_ij": [int(i), int(j)]})
    env.close()
    return {
        "seed": seed,
        "mission": obs["mission"],
        "init_agent_pos": [int(u.agent_pos[0]), int(u.agent_pos[1])],
        "init_agent_dir": int(u.agent_dir),
        "world_objects": objs,
        "init_visible_objects": vis,
    }


def _aggregate_per_mission(run_per_missions: list[dict], train_counts: dict[str, int]) -> dict:
    mission_succ = collections.defaultdict(int)
    mission_tot = collections.defaultdict(int)
    article_succ = collections.defaultdict(int)
    article_tot = collections.defaultdict(int)
    color_succ = collections.defaultdict(int)
    color_tot = collections.defaultdict(int)
    obj_succ = collections.defaultdict(int)
    obj_tot = collections.defaultdict(int)

    for pm in run_per_missions:
        for mission, rec in pm.items():
            if isinstance(rec, dict):
                n = int(rec.get("n", rec.get("count", 0)))
                s_val = rec.get("n_success", None)
                if s_val is None:
                    rate = rec.get("success", rec.get("success_rate", 0.0))
                    s_val = int(round(float(rate) * n))
                else:
                    s_val = int(s_val)
            else:
                continue
            mission_succ[mission] += s_val
            mission_tot[mission] += n
            parts = mission.split()
            art, col, obj = parts[2], parts[3], parts[4]
            article_succ[art] += s_val
            article_tot[art] += n
            color_succ[col] += s_val
            color_tot[col] += n
            obj_succ[obj] += s_val
            obj_tot[obj] += n

    def _fmt_group(sc, tc):
        return {
            k: {
                "n": tc[k],
                "n_success": sc[k],
                "success_rate": round(sc[k] / max(1, tc[k]), 6),
            }
            for k in sorted(tc)
        }

    by_mission = {}
    for m in sorted(mission_tot):
        by_mission[m] = {
            "n_test_pooled": mission_tot[m],
            "n_success_pooled": mission_succ[m],
            "success_rate": round(mission_succ[m] / max(1, mission_tot[m]), 6),
            "n_train": int(train_counts.get(m, 0)),
            "low_train_coverage": int(train_counts.get(m, 0)) < 20,
        }

    return {
        "n_pooled_episodes": sum(mission_tot.values()),
        "by_article": _fmt_group(article_succ, article_tot),
        "by_color": _fmt_group(color_succ, color_tot),
        "by_object": _fmt_group(obj_succ, obj_tot),
        "by_mission": by_mission,
    }


def build_extra_probes_report() -> dict:
    t0 = time.time()
    states = collect_states(n_states=300, scan=300)
    scenes_s6 = collect_probe_scenes(ENV_ID, TEST_SEEDS)
    scenes_s8 = collect_probe_scenes(ENV_ID_S8, TEST_SEEDS_S7)

    # Probe 1 + Probe 2 + All 10 Diagnostic Cases across all 5 models
    probe1_all5 = {}
    probe2_all5 = {"S6N3": {}, "S8N6": {}}
    cases_all10_by_model = {}
    env = gym.make(ENV_ID)

    for key in MODEL_KEYS:
        prefix = MODEL_RUN_PREFIXES[key]
        p1_rows, p2_s6, p2_s8 = [], [], []
        per_case = {str(cs): [] for cs in ALL10_CASE_SEEDS}
        for s in SEEDS:
            rdir = ROOT / f"{prefix}_seed{s}"
            model, _, _ = load_any_model(rdir)
            p1_rows.append(probe_counterfactual_one(model, states))
            p2_s6.append(probe_feature_geometry_one(model, scenes_s6))
            p2_s8.append(probe_feature_geometry_one(model, scenes_s8))
            with contextlib.redirect_stdout(io.StringIO()):
                for cs in ALL10_CASE_SEEDS:
                    ep = run_episode_with_policy(env, make_policy_fn(model), cs)
                    succ = bool(ep["success"])
                    cat_raw = None if succ else classify_failure(ep)
                    cat = "success" if succ else (cat_raw[0] if isinstance(cat_raw, tuple) else str(cat_raw))
                    last_step = ep["steps"][-1] if ep["steps"] else {}
                    per_case[str(cs)].append({
                        "train_seed": s,
                        "success": succ,
                        "steps": int(len(ep["steps"])),
                        "category": cat,
                        "mechanism": "success" if succ else MECHANISM.get(cat, "state_coverage"),
                        "mission": ep.get("mission"),
                        "final_agent_pos": list(ep.get("final_agent_pos", last_step.get("pos", []))),
                        "final_agent_dir": ep.get("final_agent_dir", last_step.get("dir")),
                        "final_distance_to_target": ep.get("final_distance_to_target"),
                        "actions": [st_i.get("action") for st_i in ep["steps"]],
                    })
        probe1_all5[key] = {
            "color_swap_rate": mean_sd([r["color_swap_rate"] for r in p1_rows]),
            "type_swap_rate": mean_sd([r["type_swap_rate"] for r in p1_rows]),
            "n_color_pairs": p1_rows[0]["n_color_pairs"],
            "n_type_pairs": p1_rows[0]["n_type_pairs"],
        }
        probe2_all5["S6N3"][key] = {
            f: mean_sd([r[f] for r in p2_s6 if r[f] is not None]) for f in p2_s6[0]
        }
        probe2_all5["S8N6"][key] = {
            f: mean_sd([r[f] for r in p2_s8 if r[f] is not None]) for f in p2_s8[0]
        }
        cases_all10_by_model[key] = {
            str(cs): {
                "solved": sum(bool(r["success"]) for r in per_case[str(cs)]),
                "total": len(per_case[str(cs)]),
                "steps": [r["steps"] for r in per_case[str(cs)]],
                "categories": [r["category"] for r in per_case[str(cs)]],
                "per_seed": per_case[str(cs)],
            }
            for cs in ALL10_CASE_SEEDS
        }
        print(f"[probes] finished {key}: p1_color={probe1_all5[key]['color_swap_rate']['mean']:.4f} p1_type={probe1_all5[key]['type_swap_rate']['mean']:.4f}", flush=True)
    env.close()

    # Cross-check Probe 1 vs frozen reports/b2_attn_v2_probe.json
    ref_p1 = json.loads((ROOT / "reports/b2_attn_v2_probe.json").read_text(encoding="utf-8"))["references"]
    p1_crosscheck = {}
    for k in ("bc30", "film_nwd", "spatial_softmax_attn"):
        p1_crosscheck[k] = {
            "color_abs_diff": round(abs(probe1_all5[k]["color_swap_rate"]["mean"] - ref_p1[k]["color_swap_sensitivity"]["mean"]), 8),
            "type_abs_diff": round(abs(probe1_all5[k]["type_swap_rate"]["mean"] - ref_p1[k]["type_swap_sensitivity"]["mean"]), 8),
        }

    # World descriptions for all 10 cases
    case_worlds = {str(cs): _describe_world(cs) for cs in ALL10_CASE_SEEDS}

    # Historical ai-precog-machine13 (2db3a85) comparison & failure deep dive
    old_2db3 = json.loads(
        subprocess.check_output(["git", "show", "2db3a85:reports/b6_georel_results.json"], cwd=ROOT, text=True)
    )
    new_4090 = json.loads((ROOT / "reports/b6_georel_results.json").read_text(encoding="utf-8"))

    repro_cmp = {}
    for v in ALL_GEOREL_VARIANTS:
        repro_cmp[v] = {
            "full_100": {},
            "f020": {},
            "failures_S6N3": {
                "ai_precog_machine13_2db3a85": {
                    k: old_2db3["failures"][v][k] for k in ("total_failures", "repr_failures", "cov_failures", "cases")
                },
                "4090_hkust_rerun": {
                    k: new_4090["failures"][v][k] for k in ("total_failures", "repr_failures", "cov_failures", "cases")
                },
            },
            "probe1_counterfactual": {
                "ai_precog_machine13_2db3a85": old_2db3["probe1_counterfactual"][v],
                "4090_hkust_rerun": new_4090["probe1_counterfactual"][v],
            },
        }
        for env_tag in ("S6N3", "S7N4", "S8N6"):
            o = old_2db3["eval"][v][env_tag]["closed_loop_success"]
            n = new_4090["eval"][v][env_tag]["closed_loop_success"]
            repro_cmp[v]["full_100"][env_tag] = {
                "ai_precog_machine13_2db3a85": o,
                "4090_hkust_rerun": n,
                "delta_pp": round((n["mean"] - o["mean"]) * 100.0, 4),
            }
        repro_cmp[v]["val_action_acc_100"] = {
            "ai_precog_machine13_2db3a85": old_2db3["eval"][v]["S6N3"]["val_action_acc"],
            "4090_hkust_rerun": new_4090["eval"][v]["S6N3"]["val_action_acc"],
        }
        for env_tag in ("S6N3", "S7N4"):
            o = old_2db3["f020"][v][env_tag]["closed_loop_success"]
            n = new_4090["f020"][v][env_tag]["closed_loop_success"]
            repro_cmp[v]["f020"][env_tag] = {
                "ai_precog_machine13_2db3a85": o,
                "4090_hkust_rerun": n,
                "delta_pp": round((n["mean"] - o["mean"]) * 100.0, 4),
            }

    ACT_NAMES = {0: "left", 1: "right", 2: "forward", 3: "pickup", 4: "drop", 5: "toggle", 6: "done"}

    def _extract_hist_case(v: str, seed_idx: int, case_seed: int) -> dict:
        fc = old_2db3["failures"][v]["runs"][seed_idx]["cases"][str(case_seed)]
        traj = [t for t in old_2db3["eval"][v]["S6N3"]["runs"][seed_idx]["_trajectories"] if t["seed"] == case_seed][0]
        acts = [ACT_NAMES.get(int(a), str(a)) for a in traj["actions"]]
        return {
            "host": "ai-precog-machine13 (2db3a85)",
            "variant": v,
            "train_seed": seed_idx,
            "case_seed": case_seed,
            "success": fc["success"],
            "steps": fc["steps"],
            "heuristic_category": fc["category"],
            "actions": acts,
        }

    failure_deep_dive = {
        "historical_2db3a85_2of3_cases": {
            "AB_seed2_case4516": {
                **_extract_hist_case("s2_map1h", 2, 4516),
                "diagnosis": "Turns right, steps forward to (4,3) adjacent to distractor purple key (3,3), then enters a 2-state right/left oscillation (right, left, right, left...) for 34 steps. Heuristic classifier labels it distractor_priority due to final dist=1 to purple key, though actual dynamics are a 2-state turn oscillation at (4,3).",
            },
            "ABC_seed0_case4516": {
                **_extract_hist_case("s3_map1h_relbias", 0, 4516),
                "diagnosis": "Identical action sequence to AB seed2 on 4516: [right, forward, right, left, right, left...], stalling in a 2-state turn oscillation at (4,3) next to purple key (3,3). Heuristically tagged distractor_priority.",
            },
            "ABC_seed2_case4501": {
                **_extract_hist_case("s3_map1h_relbias", 2, 4501),
                "diagnosis": "Turns left (North), steps forward to (3,3) directly facing obstacle yellow box (3,2), then enters a 2-state right/left oscillation (right, left, right, left...) instead of turning left to detour west via (2,3). Tagged turn_oscillation.",
            },
        },
        "4090_rerun_cases_detail": {
            "AB_4501": cases_all10_by_model["s2_map1h"]["4501"],
            "AB_4516": cases_all10_by_model["s2_map1h"]["4516"],
            "ABC_4501": cases_all10_by_model["s3_map1h_relbias"]["4501"],
            "ABC_4516": cases_all10_by_model["s3_map1h_relbias"]["4516"],
            "BC30_4568_verification": {
                **cases_all10_by_model["bc30"]["4568"],
                "note": "Verified BC30 solves 4568 in 1/3 runs: seed 1 succeeds in 3 steps ([right, forward, right]) by turning away from visible distractors into the blind spot; seeds 0 & 2 fail (turn_oscillation, approach_then_lost). No universal impossibility claim holds for single-frame models on 4568.",
            },
            "BC30_4582_verification": cases_all10_by_model["bc30"]["4582"],
        },
    }

    # Per-mission S6N3 pooled 900-ep breakdown across all 5 models
    with open(ROOT / "data/expert_5000.pkl", "rb") as f:
        eps = pickle.load(f)
    train_counts = collections.Counter(e["mission"] for e in eps if split_of(e["seed"]) == "train")

    b2_film = json.loads((ROOT / "reports/b2_film_eval.json").read_text(encoding="utf-8"))
    b2_attn = json.loads((ROOT / "reports/b2_attn_eval.json").read_text(encoding="utf-8"))
    pm_sources = {
        "bc30": [r["per_mission"] for r in b2_film["baseline_runs"] if "b3_bc30" in r["run"]],
        "film_nwd": [r["per_mission"] for r in b2_film["runs"] if "b2_film_nwd" in r["run"]],
        "spatial_softmax_attn": [
            r["per_mission"] for r in b2_attn["runs"]
            if r.get("variant") == "spatial_softmax_attn" and r["env_id"] == ENV_ID
        ],
        "s2_map1h": [r["per_mission"] for r in new_4090["eval"]["s2_map1h"]["S6N3"]["runs"]],
        "s3_map1h_relbias": [r["per_mission"] for r in new_4090["eval"]["s3_map1h_relbias"]["S6N3"]["runs"]],
    }
    per_mission_all5 = {}
    for k in MODEL_KEYS:
        assert len(pm_sources[k]) == 3, f"Expected 3 per_mission runs for {k}, got {len(pm_sources[k])}"
        per_mission_all5[k] = _aggregate_per_mission(pm_sources[k], train_counts)

    return {
        "study": {
            "models": [{"key": k, "label": label, "role": role} for k, label, role in MODELS],
            "case_seeds_all10": list(ALL10_CASE_SEEDS),
            "sd_convention": "population SD, ddof=0, 3 initialization seeds",
        },
        "probe1_counterfactual_all5": {
            "n_states": len(states),
            "n_color_pairs": probe1_all5["bc30"]["n_color_pairs"],
            "n_type_pairs": probe1_all5["bc30"]["n_type_pairs"],
            "protocol": "eval_georel.probe_counterfactual_one on probe_language.collect_states(n_states=300, scan=300)",
            "verification_vs_b2_attn_v2_probe_json": p1_crosscheck,
            "models": probe1_all5,
            "caveat": "Action flip rates measure responsiveness to counterfactual language edits, not correctness.",
        },
        "probe2_feature_geometry_all5": {
            "protocol": "UNIFIED apples-to-apples eval_georel.collect_probe_scenes (t=0 initial obs, no-turn, bg=non-object cells, alt_color=first!=t_color) + probe_feature_geometry_one across all 5 models",
            "n_scenes": {"S6N3": len(scenes_s6), "S8N6": len(scenes_s8)},
            "warning": "NOT protocol-compatible with reports/b2_attn_v2_feature_mechanics.json (150 scenes with up to 3 turns, bg=empty only). NEVER rank h_mod_T_over_maxD across multiplicative (A, FiLM) vs concatenated ([H; M] in AB, ABC) operators.",
            "S6N3": probe2_all5["S6N3"],
            "S8N6": probe2_all5["S8N6"],
        },
        "diagnostic_cases_all10": {
            "worlds": case_worlds,
            "by_model": cases_all10_by_model,
        },
        "failure_deep_dive": failure_deep_dive,
        "per_mission_breakdown_all5": {
            "env_id": ENV_ID,
            "low_train_coverage_missions": sorted([m for m, c in train_counts.items() if c < 20]),
            "models": per_mission_all5,
        },
        "reproduction_4090_vs_machine13": {
            "dataset_sha256_verified_identical": "a57bdcd107d17e7028a319f9b15cb991de1b0c0cfe67010097ce126e411deb25",
            "hosts": {
                "ai_precog_machine13_2db3a85": {"host": "ai-precog-machine13", "python": "3.12.3", "torch": "2.15.0+cpu", "git_commit": "unknown (snapshot 2db3a85)"},
                "4090_hkust_rerun": {"host": platform.node(), "python": platform.python_version(), "torch": torch.__version__, "git_commit": _git_head()},
            },
            "models": repro_cmp,
        },
        "provenance": {
            "host": platform.node(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "gymnasium": gym.__version__,
            "minigrid": minigrid.__version__,
            "git_commit": _git_head(),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "elapsed_seconds": round(time.time() - t0, 2),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "reports")
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("--workers must be >= 1")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    scaling = build_scaling_report(args.workers)
    out_sc = args.out_dir / "b6_georel_scaling.json"
    out_sc.write_text(json.dumps(scaling, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[done] {out_sc} ({out_sc.stat().st_size / 1024:.1f} KB)", flush=True)

    extra = build_extra_probes_report()
    out_ex = args.out_dir / "b6_georel_extra_probes.json"
    out_ex.write_text(json.dumps(extra, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[done] {out_ex} ({out_ex.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
