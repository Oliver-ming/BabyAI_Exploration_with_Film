"""Render a crisp 35-48s 3-column demo rollout GIF for the ABC Attention Fusion mainline.

Uses seed-0 checkpoints trained/verified on 4090 (zero cherry-picking) and displays exact
3-seed [solved/3] counts read directly from reports/b6_georel_extra_probes.json.

Output:
  - videos/demo_abc_mainline.gif
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import contextlib
import io
import json
import sys
from pathlib import Path

import gymnasium as gym
import minigrid  # noqa: F401
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "branches" / "_shared"))
sys.path.insert(0, str(ROOT / "branches" / "b6_georel_unified"))
sys.path.insert(0, str(ROOT / "branches" / "b2_attn"))
sys.path.insert(0, str(ROOT / "branches" / "b2_film"))
sys.path.insert(0, str(ROOT / "src"))

from common import ENV_ID  # noqa: E402
from eval_georel import load_any_model  # noqa: E402
from film_policy import make_policy_fn  # noqa: E402

FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
f_title = ImageFont.truetype(FONT_BOLD, 22)
f_sub = ImageFont.truetype(FONT_REG, 15)
f_lab = ImageFont.truetype(FONT_BOLD, 19)
f_stat = ImageFont.truetype(FONT_BOLD, 18)
f_plb = ImageFont.truetype(FONT_BOLD, 17)
f_pl = ImageFont.truetype(FONT_REG, 14)

W, H = 900, 500
PANEL = 252
STEP_MS = 185

NAVY = (17, 43, 92)
GREY = (85, 95, 107)
RED = (192, 57, 43)
GREEN = (14, 150, 100)
COL_BC = (217, 115, 13)
COL_FILM = (100, 116, 139)
COL_A = (37, 99, 235)
COL_AB = (234, 88, 12)
COL_ABC = (15, 118, 110)

RUN_DIRS_S0 = {
    "bc30": "runs/b3_bc30_seed0",
    "film_nwd": "runs/b2_film_nwd_seed0",
    "spatial_softmax_attn": "runs/b2_attn_spatial_softmax_attn_seed0",
    "s2_map1h": "runs/b6_georel_s2_map1h_seed0",
    "s3_map1h_relbias": "runs/b6_georel_s3_map1h_relbias_seed0",
}


def rollout_frames(model, seed: int) -> tuple[list[np.ndarray], dict]:
    env = gym.make(ENV_ID, render_mode="rgb_array")
    policy = make_policy_fn(model)
    frames = []
    with contextlib.redirect_stdout(io.StringIO()):
        obs, _ = env.reset(seed=seed)
        mission = obs["mission"]
        frames.append(env.render())
        success = False
        steps = 0
        for _ in range(36):
            action = policy(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            steps += 1
            frames.append(env.render())
            if terminated or truncated:
                success = bool(reward > 0)
                break
    env.close()
    return frames, {"mission": mission, "success": success, "steps": steps}


def centered(draw, y, text, font, fill=NAVY):
    w = draw.textlength(text, font=font)
    assert w <= W - 16, f"Text too wide ({w:.1f}px): {text}"
    draw.text(((W - w) / 2, y), text, font=font, fill=fill)


def main() -> None:
    extra = json.loads((ROOT / "reports/b6_georel_extra_probes.json").read_text(encoding="utf-8"))
    by_model = extra["diagnostic_cases_all10"]["by_model"]

    def tag_cnt(model_key: str, seed: int) -> str:
        c = by_model[model_key][str(seed)]
        return f"[{c['solved']}/{c['total']}]"

    clips = [
        (4502, "Crowded yellow-key distractors: late-concat BC30 & FiLM fail; ABC solves 3/3", [
            ("bc30", f"BC30 (s0) {tag_cnt('bc30', 4502)}", COL_BC),
            ("film_nwd", f"FiLM (s0) {tag_cnt('film_nwd', 4502)}", COL_FILM),
            ("s3_map1h_relbias", f"ABC Ours (s0) {tag_cnt('s3_map1h_relbias', 4502)}", COL_ABC),
        ]),
        (4501, "Detour around yellow-box obstacle: comparing A, AB, and ABC (all seed 0)", [
            ("spatial_softmax_attn", f"A: Softmax {tag_cnt('spatial_softmax_attn', 4501)}", COL_A),
            ("s2_map1h", f"AB: Map-Inj {tag_cnt('s2_map1h', 4501)}", COL_AB),
            ("s3_map1h_relbias", f"ABC Ours {tag_cnt('s3_map1h_relbias', 4501)}", COL_ABC),
        ]),
        (4516, "Dual partial distractors (purple key + grey box): BC30 vs AB vs ABC (seed 0)", [
            ("bc30", f"BC30 (s0) {tag_cnt('bc30', 4516)}", COL_BC),
            ("s2_map1h", f"AB: Map-Inj {tag_cnt('s2_map1h', 4516)}", COL_AB),
            ("s3_map1h_relbias", f"ABC Ours {tag_cnt('s3_map1h_relbias', 4516)}", COL_ABC),
        ]),
        (4568, "Hard POMDP blind spot (target behind agent): BC30 1/3 (s1), AB & ABC 0/3", [
            ("bc30", f"BC30 (s0) {tag_cnt('bc30', 4568)}", COL_BC),
            ("s2_map1h", f"AB: Map-Inj {tag_cnt('s2_map1h', 4568)}", COL_AB),
            ("s3_map1h_relbias", f"ABC Ours {tag_cnt('s3_map1h_relbias', 4568)}", COL_ABC),
        ]),
    ]

    # Load seed-0 models once and roll out needed clips
    models = {k: load_any_model(ROOT / rd)[0] for k, rd in RUN_DIRS_S0.items()}
    rollouts = {}
    metas = {}
    for seed, _, spec in clips:
        for mkey, _, _ in spec:
            if (mkey, seed) not in rollouts:
                frs, meta = rollout_frames(models[mkey], seed)
                rollouts[(mkey, seed)] = frs
                metas[(mkey, seed)] = meta

    def make_poster():
        s, t = 4502, 7
        im = Image.new("RGB", (W, H), "white")
        dr = ImageDraw.Draw(im)
        mission = metas[("bc30", s)]["mission"]
        centered(dr, 10, f"ABC Attention Fusion · seed {s} ({mission})", f_title)
        centered(dr, 44, "Unseen S6N3 rollouts (seed 0 across all clips; brackets = 3-seed [solved/3] on 4090)", f_sub, COL_ABC)

        P = 232
        xs = [36, 334, 632]
        cols = clips[0][2]
        for x, (mkey, lab, col) in zip(xs, cols):
            m = metas[(mkey, s)]
            frs = rollouts[(mkey, s)]
            dr.text((x, 74), lab, font=f_lab, fill=col)
            k = min(t, len(frs) - 1)
            img = Image.fromarray(frs[k]).resize((384, 384), Image.NEAREST).resize((P, P), Image.LANCZOS)
            im.paste(img, (x, 102))
            dr.rectangle([x - 3, 99, x + P + 2, 102 + P + 2], outline=col, width=3)
            if k == len(frs) - 1 and m["success"]:
                st_txt, c = f"SUCCESS: {m['steps']} steps", GREEN
            else:
                st_txt, c = "confused -> timeout 36", RED
            dr.text((x, 102 + P + 6), st_txt, font=f_stat, fill=c)

        dr.text((28, 376), "Demo playlist (4 unseen diagnostic seeds, all seed-0 checkpoints):", font=f_plb, fill=NAVY)
        lines = [
            f"1. 4502 keys: BC30 {tag_cnt('bc30', 4502)}, FiLM {tag_cnt('film_nwd', 4502)} -> ABC {tag_cnt('s3_map1h_relbias', 4502)} (7 st)",
            f"2. 4501 detour: A {tag_cnt('spatial_softmax_attn', 4501)}, AB {tag_cnt('s2_map1h', 4501)} -> ABC {tag_cnt('s3_map1h_relbias', 4501)} (8 st)",
            f"3. 4516 box: BC30 {tag_cnt('bc30', 4516)} -> AB {tag_cnt('s2_map1h', 4516)}, ABC {tag_cnt('s3_map1h_relbias', 4516)} (8 st)",
            f"4. 4568 blind spot: BC30 {tag_cnt('bc30', 4568)}, AB {tag_cnt('s2_map1h', 4568)}, ABC {tag_cnt('s3_map1h_relbias', 4568)}",
        ]
        for j, it in enumerate(lines):
            assert dr.textlength(it, font=f_pl) < 428, f"Playlist too wide: {it}"
            dr.text((28 + (j % 2) * 442, 408 + (j // 2) * 32), it, font=f_pl, fill=GREY)
        return im

    def make_frame(ci, s, subtitle, spec, t):
        im = Image.new("RGB", (W, H), "white")
        dr = ImageDraw.Draw(im)
        mission = metas[(spec[0][0], s)]["mission"]
        centered(dr, 10, f"{ci}/4 · seed {s} · '{mission}'", f_title)
        centered(dr, 44, subtitle, f_sub, GREY)
        xs = [30, 324, 618]
        for x, (mkey, lab, col) in zip(xs, spec):
            m = metas[(mkey, s)]
            frs = rollouts[(mkey, s)]
            dr.text((x, 82), lab, font=f_lab, fill=col)
            k = min(t, len(frs) - 1)
            img = Image.fromarray(frs[k]).resize((384, 384), Image.NEAREST).resize((PANEL, PANEL), Image.LANCZOS)
            im.paste(img, (x, 114))
            dr.rectangle([x - 3, 111, x + PANEL + 2, 114 + PANEL + 2], outline=col, width=3)
            done = k == len(frs) - 1
            if done and m["success"]:
                st_txt, c = f"SUCCESS: {m['steps']} steps", GREEN
            elif done:
                st_txt, c = "TIMEOUT (36 steps)", RED
            else:
                st_txt, c = f"step {k}/36", GREY
            dr.text((x, 114 + PANEL + 10), st_txt, font=f_stat, fill=c)
        return im

    frames, durs = [], []
    frames.append(make_poster())
    durs.append(2800)
    for ci, (s, sub, spec) in enumerate(clips, 1):
        n = max(len(rollouts[(mkey, s)]) for mkey, _, _ in spec)
        for t in range(n):
            frames.append(make_frame(ci, s, sub, spec, t))
            durs.append(900 if t == 0 else STEP_MS)
        durs[-1] = 2000

    pal = [fr.convert("P", palette=Image.ADAPTIVE, colors=128) for fr in frames]
    out = ROOT / "videos/demo_abc_mainline.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=durs, loop=0, optimize=True)
    tot = sum(durs) / 1000.0
    assert 30.0 <= tot <= 60.0, f"GIF duration {tot:.1f}s outside 30-60s handbook window"
    print(f"[done] {out} ({len(frames)} frames, {tot:.1f}s, {out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
