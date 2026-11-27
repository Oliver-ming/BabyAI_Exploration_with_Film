"""Task-example figure (slide 2: seed 4502 crowded keys), demo poster frame,
and canonical 10-case x 5-model ABC solve metadata (`assets/cases_abc.json`).

All solve counts and per-seed step traces are read strictly from
`src/remote/json/b6_georel_extra_probes.json` (canonical 4090 rerun).
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "assets"
J = ROOT / "src/remote/json"

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"],
    "font.size": 14,
    "savefig.dpi": 300,
})

# --- 1. Annotated task example: seed 4502 'go to the purple key', t=2 (facing room) ---
d = np.load(ROOT / "src/rollouts_attn.npz")
img = d["mhrel_4502"][2]  # after turning to illuminate the room
fig, ax = plt.subplots(figsize=(4.05, 3.75))
ax.imshow(img, extent=(0, 6, 6, 0), interpolation="nearest")
ax.set_xticks([])
ax.set_yticks([])
for sp in ax.spines.values():
    sp.set_visible(False)
kw = dict(fontsize=12.8, fontweight="bold", arrowprops=dict(arrowstyle="-|>", lw=2, color="#111"), ha="center")
ax.annotate(
    "target:\npurple key", xy=(1.5, 1.5), xytext=(1.35, 5.35), color="#7B2FBE",
    bbox=dict(fc="white", ec="#7B2FBE", lw=1.6, pad=0.25), **kw,
)
ax.annotate(
    "2 yellow-key\ndistractors", xy=(2.9, 2.0), xytext=(4.35, 5.35), color="#B45309",
    bbox=dict(fc="white", ec="#B45309", lw=1.5, pad=0.25), **kw,
)
ax.annotate(
    "agent (7×7 view)", xy=(4.5, 3.5), xytext=(3.8, 0.52), color="#C0392B",
    bbox=dict(fc="white", ec="#C0392B", lw=1.5, pad=0.25), **kw,
)
ax.set_title("seed 4502: 'go to the purple key'", fontsize=13.8, fontweight="bold", pad=6, color="#112B5C")
fig.tight_layout(pad=0.2)
fig.savefig(A / "p_task.png", dpi=300)
plt.close(fig)

# --- 2. Extract poster frame from synced demo_abc_mainline.gif ---
gif_path = A / "demo_abc_mainline.gif"
if gif_path.exists():
    with Image.open(gif_path) as gim:
        gim.seek(0)
        gim.convert("RGB").save(A / "demo_abc_poster.png", optimize=True)

# --- 3. Verify all 10 t=0 thumbnails (384x384 Image.NEAREST) ---
ALL_10_SEEDS = [4501, 4502, 4516, 4560, 4565, 4568, 4570, 4582, 4630, 4716]
for s in ALL_10_SEEDS:
    thumb = A / f"case_{s}_t0.png"
    if f"mhrel_{s}" in d.files:
        Image.fromarray(d[f"mhrel_{s}"][0]).resize((384, 384), Image.NEAREST).save(thumb)
    assert thumb.exists(), f"Missing t=0 thumbnail: {thumb}"

# --- 4. Canonical 10-case x 5-model JSON strictly from b6_georel_extra_probes.json ---
extra = json.loads((J / "b6_georel_extra_probes.json").read_text(encoding="utf-8"))
worlds = extra["diagnostic_cases_all10"]["worlds"]
by_model = extra["diagnostic_cases_all10"]["by_model"]
hist_m13 = extra["failure_deep_dive"]["historical_2db3a85_2of3_cases"]

MODEL_MAP = [
    ("bc30", "bc30"),
    ("film", "film_nwd"),
    ("a", "spatial_softmax_attn"),
    ("ab", "s2_map1h"),
    ("abc", "s3_map1h_relbias"),
]

CASE_ROLES = {
    "4501": "Detour around blocking yellow box",
    "4502": "Crowded yellow-key distractors",
    "4516": "Same-color distractor (purple key vs box)",
    "4560": "Nearest-distractor shortcut (grey ball)",
    "4565": "Blocking same-color yellow balls",
    "4568": "Behind-agent 7×7 POMDP blind spot",
    "4570": "Three different-color balls",
    "4582": "Near-color blue vs purple box",
    "4630": "Approach-then-lost (grey key)",
    "4716": "In-view orientation / turn oscillation",
}

M13_NOTES = {
    "4501": {
        "ab_m13_solved": 3,
        "abc_m13_solved": 2,
        "note": (
            "Historical ai-precog-machine13 (2db3a85): AB solved 3/3 while ABC solved 2/3 "
            f"(seed 2: {hist_m13['ABC_seed2_case4501']['heuristic_category']}, 36 steps, right/left loop facing yellow box)."
        ),
    },
    "4516": {
        "ab_m13_solved": 2,
        "abc_m13_solved": 2,
        "note": (
            "Historical ai-precog-machine13 (2db3a85): both AB (seed 2) and ABC (seed 0) solved 2/3, "
            "each entering an identical 2-state right/left oscillation at (4,3) next to purple key (3,3)."
        ),
    },
}

cases_abc = {}
for s in ALL_10_SEEDS:
    sk = str(s)
    w = worlds[sk]
    entry = {
        "seed": s,
        "mission": w["mission"],
        "role": CASE_ROLES[sk],
        "thumbnail": f"assets/case_{s}_t0.png",
        "init_agent_pos": w["init_agent_pos"],
        "init_agent_dir": w["init_agent_dir"],
        "world_objects": w["world_objects"],
        "models": {},
    }
    for short_k, raw_k in MODEL_MAP:
        mdata = by_model[raw_k][sk]
        per_seed = mdata["per_seed"]
        entry["models"][short_k] = {
            "n_solved": int(mdata["solved"]),
            "total": int(mdata["total"]),
            "per_seed": [[bool(r["success"]), int(r["steps"])] for r in per_seed],
            "categories": [r["category"] for r in per_seed],
        }
    if sk in M13_NOTES:
        entry["machine13_note"] = M13_NOTES[sk]
    cases_abc[sk] = entry

# Mandatory sanity assertion: BC30 4568 = 1/3 (seed 1, 3 steps)
bc_4568 = cases_abc["4568"]["models"]["bc30"]
assert bc_4568["n_solved"] == 1 and bc_4568["per_seed"][1] == [True, 3], f"Unexpected BC30 4568: {bc_4568}"
for mk in ("film", "a", "ab", "abc"):
    assert cases_abc["4568"]["models"][mk]["n_solved"] == 0, f"Unexpected {mk} 4568"

(A / "cases_abc.json").write_text(json.dumps(cases_abc, indent=2), encoding="utf-8")
print("Saved p_task.png (300 DPI), demo_abc_poster.png, and cases_abc.json (10 cases x 5 models).")
for sk, e in cases_abc.items():
    row = "  ".join(f"{k}:{e['models'][k]['n_solved']}/3" for k, _ in MODEL_MAP)
    print(f"  {sk} ({e['mission']:22s}) | {row}")
