"""Qualitative frame-strip figures for OBS-Diff-Video.

Design: one figure per demo prompt. Rows are grouped by method (Dense / OBS-Diff / L1), method
identity carried by a colored accent bar plus an always-visible text label, sparsity and MACs as
secondary text, and a motion number per row (mean frame-to-frame luminance change, with the ratio
against Dense). Frames are 6 evenly spaced samples across the clip.

The 3-series categorical palette is the dataviz-skill reference palette, slots 1-3 in order
(#2a78d6, #eb6834, #1baf7a); it passes all hard gates, and the aqua slot's sub-3:1 contrast is
covered by the per-row text labels (the documented relief).

  python scripts/make_figures.py [--out figures] [--only panda]
"""
import argparse
import json
import os
import pathlib
import re

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parent.parent
FONT_DIR = pathlib.Path(os.environ.get("FONT_DIR", "/tmp/inter/extras/ttf"))
PROMPTS = ROOT / "data" / "demo_prompts.txt"

# short, space-free figure names (markdown links break on spaces)
SLUGS = {
    "A cat and a dog wearing boxing gloves, sparring in a boxing ring under bright spotlights, "
    "a referee watching from the side.": "boxing",
    "A close-up of a hummingbird hovering in front of a red flower, its wings blurring as it "
    "drinks nectar.": "hummingbird",
    "A corgi riding a skateboard down a busy city street at sunset, weaving between pedestrians.": "corgi",
    "A line of penguins sliding one by one down a snowy hill and splashing into the ocean.": "penguins",
    "An astronaut playing an electric guitar while floating weightlessly inside a space station, "
    "cables drifting around him.": "astronaut",
    "A panda in a basketball jersey dunking a basketball into a hoop on an outdoor court, "
    "the net swinging.": "panda",
    "A teddy bear DJing at a nightclub, spinning turntables under flashing colorful lights, "
    "a crowd of toy animals dancing below the stage.": "teddy_dj",
    "A tiny robot chef flipping pancakes in a futuristic kitchen, flour dust floating in the air.": "robot_chef",
}

INK, INK2, INK3 = (11, 11, 11), (82, 81, 78), (146, 144, 139)
RULE, BORDER, PANEL, SURFACE = (233, 233, 230), (219, 219, 215), (251, 251, 249), (255, 255, 255)

DENSE_C, OBS_C, L1_C = (42, 120, 214), (235, 104, 52), (27, 175, 122)   # slots 1,2,3

# config -> (method, kept heads, kept ffn, label, accent)
ROWS = [
    ("dense",   "Dense",    None, None, None, DENSE_C),
    ("obs_s15", "OBS-Diff", 10, 7616, 0.155, OBS_C),
    ("obs_s25", "OBS-Diff", 9, 6720, 0.238, OBS_C),
    ("l1_s15",  "L1",       10, 7616, 0.155, L1_C),
    ("l1_s25",  "L1",       9, 6720, 0.238, L1_C),
]
SS = 2  # supersample factor


def font(name, size):
    return ImageFont.truetype(str(FONT_DIR / name), int(size * SS))


def load_frames(path):
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        w, h = s.codec_context.width, s.codec_context.height
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(s)]
    return frames, w, h


def motion(frames):
    g = [f.astype(np.float32).mean(axis=2) for f in frames]
    return float(np.mean([np.abs(g[i] - g[i - 1]).mean() for i in range(1, len(g))]))


def wrap(draw, text, fnt, max_w):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=fnt) <= max_w * SS:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines[:2]


def make(prompt, cfg_dir, out_dir, n_samples=6):
    per = {}
    for key, *_ in ROWS:
        fr, w, h = load_frames(cfg_dir / key / f"{prompt}-0.mp4")
        per[key] = (fr, motion(fr))
    n = len(per["dense"][0])
    idx = [int(round(x)) for x in np.linspace(0, n - 1, n_samples)]
    dense_m = per["dense"][1]

    M, LABW, FW, GAP, RW = 44, 168, 246, 8, 122
    FH = round(FW * h / w)
    W = M * 2 + LABW + n_samples * FW + (n_samples - 1) * GAP + RW
    group_gap, row_gap = 30, 10

    # measure the header so the canvas is exactly as tall as the content
    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    f_prompt = font("InterDisplay-SemiBold.ttf", 17)
    head_lines = wrap(probe, prompt, f_prompt, W - 2 * M - 40)
    header_h = len(head_lines) * 23 + 18 + 24
    top = M + header_h + 20
    H = top + len(ROWS) * FH + group_gap * 2 + row_gap * 3 + M

    img = Image.new("RGB", (W * SS, H * SS), SURFACE)
    d = ImageDraw.Draw(img)

    f_sub = font("Inter-Regular.ttf", 11)
    f_name = font("Inter-SemiBold.ttf", 12)
    f_cfg = font("Inter-Regular.ttf", 10.5)
    f_lab = font("Inter-Medium.ttf", 8.5)
    f_val = font("InterDisplay-SemiBold.ttf", 16)
    f_ratio = font("Inter-Regular.ttf", 10)
    f_time = font("Inter-Regular.ttf", 10)

    def L(x):  # logical -> device
        return x * SS

    # header
    y = L(M)
    for line in head_lines:
        d.text((L(M), y), line, font=f_prompt, fill=INK)
        y += L(23)
    d.text((L(M), y + L(4)),
           "Wan2.1-T2V-1.3B  ·  480p  ·  81 frames  ·  50 steps  ·  CFG 5", font=f_sub, fill=INK3)
    y += L(34)
    d.line([(L(M), y), (L(W - M), y)], fill=RULE, width=max(1, SS // 2))

    # time axis
    for j, i in enumerate(idx):
        x = L(M + LABW + j * (FW + GAP) + FW / 2)
        t = f"{i / 16:.0f}s"
        d.text((x - d.textlength(t, font=f_time) / 2, y + L(8)), t, font=f_time, fill=INK3)

    # rows
    y = top
    for k, (key, name, _, _, macs, accent) in enumerate(ROWS):
        if k in (1, 3):  # hairline above each multi-row group
            d.line([(L(M), L(y - group_gap / 2)), (L(W - M), L(y - group_gap / 2))],
                   fill=RULE, width=max(1, SS // 2))
        frames, m = per[key]

        # small colored chip carries method identity; all text stays in ink tokens
        d.rounded_rectangle([L(M), L(y + 5), L(M + 7), L(y + 12)], radius=L(1.5), fill=accent or DENSE_C)
        d.text((L(M + 15), L(y + 2)), name, font=f_name, fill=INK)
        sub = "unpruned" if key == "dense" else f"{macs*100:.0f}%  ·  −{macs*100:.1f}% MACs"
        d.text((L(M + 15), L(y + 21)), sub, font=f_cfg, fill=INK3)

        for j, i in enumerate(idx):
            x = L(M + LABW + j * (FW + GAP))
            img.paste(Image.fromarray(frames[i]).resize((L(FW), L(FH)), Image.LANCZOS), (x, L(y)))
            d.rounded_rectangle([x, L(y), x + L(FW) - 1, L(y + FH) - 1], radius=L(3),
                                outline=BORDER, width=max(1, SS // 2))

        rx = L(M + LABW + n_samples * FW + (n_samples - 1) * GAP + 18)
        d.text((rx, L(y + 6)), "MOTION", font=f_lab, fill=INK3)
        d.text((rx, L(y + 17)), f"{m:.2f}", font=f_val, fill=INK)
        if key == "dense":
            d.text((rx, L(y + 42)), "reference", font=f_ratio, fill=INK3)
        else:
            d.text((rx, L(y + 42)), f"×{m / dense_m:.2f}", font=f_ratio, fill=INK2)

        y += FH + (group_gap if k in (0, 2) else row_gap)

    out = out_dir / "frame_grids"
    out.mkdir(parents=True, exist_ok=True)
    slug = SLUGS.get(prompt) or re.sub(r"[^a-z0-9]+", "_", prompt.lower())[:48].strip("_")
    big = img.resize((W, H), Image.LANCZOS)
    big.save(out / f"{slug}.png")
    big.save(out / f"{slug}.jpg", "JPEG", quality=93, optimize=True, progressive=True)
    print(f"{slug}: {W}x{H}")
    return {r[0]: per[r[0]][1] for r in ROWS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default="runs/wan13b_struct")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    cfg_dir = ROOT / args.run_dir / "demo_videos"
    out_dir = ROOT / args.out
    prompts = [l.strip() for l in open(PROMPTS) if l.strip()]
    if args.only:
        prompts = [p for p in prompts if args.only.lower() in p.lower()]
    scores = {}
    for p in prompts:
        scores[p] = make(p, cfg_dir, out_dir)
    (out_dir / "frame_grids" / "motion_scores.json").write_text(json.dumps(scores, indent=1))


if __name__ == "__main__":
    main()
