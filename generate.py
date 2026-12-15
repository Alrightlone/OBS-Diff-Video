"""Generate Wan2.1-T2V videos for a subset of VBench dimensions.

One process per GPU; every process walks the same ordered work list and takes
items i % world == rank. Items are ordered by sample index first, so index 0 of
every prompt finishes before any index 1 starts: a partial run is already a
usable 1-sample-per-prompt pilot, and later indices extend it without waste.
Existing videos are skipped, so the run can be restarted at any point.

Videos: <out_dir>/<prompt>-<index>.mp4 (VBench standard naming). Nothing else may live in
        out_dir: VBench takes the expected suffix from the first entry of os.listdir(out_dir).
Logs:   <log_dir>/gen_rank<r>.jsonl (default: <out_dir>/../../genlog/<config>).
Seeds:  seed_base + index for every prompt and every model, so dense and pruned
        runs see identical initial noise (paired comparison).
"""
import argparse
import json
import os
import time

import torch

from obs_diff_video import WAN_NEGATIVE_PROMPT, load_pruned_transformer


def vbench_prompts(full_info, dims):
    with open(full_info) as f:
        info = json.load(f)
    return sorted({e["prompt_en"] for e in info if set(e["dimension"]) & set(dims)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--prune_dir", default=None, help="output of prune_wan.py prune; omit for the dense model")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--log_dir", default=None)
    ap.add_argument("--full_info", default=None, help="required unless --prompts_file is given")
    ap.add_argument("--dims", default="subject_consistency,dynamic_degree,aesthetic_quality,imaging_quality")
    ap.add_argument("--prompts_file", default=None,
                    help="plain text, one prompt per line, in place of --full_info/--dims "
                         "(e.g. for a hand-picked qualitative set rather than a VBench dimension)")
    ap.add_argument("--indices", default="0,1,2,3,4")
    ap.add_argument("--limit", type=int, default=None, help="only the first N prompts (smoke tests)")
    ap.add_argument("--seed_base", type=int, default=0)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--num_frames", type=int, default=81)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--num_inference_steps", type=int, default=50)
    ap.add_argument("--guidance_scale", type=float, default=5.0)
    args = ap.parse_args()

    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    from diffusers import AutoencoderKLWan, WanPipeline
    from diffusers.utils import export_to_video

    assert args.prompts_file or args.full_info, "need --prompts_file or --full_info"
    if args.prompts_file:
        prompts = [l.strip() for l in open(args.prompts_file) if l.strip()][: args.limit]
    else:
        prompts = vbench_prompts(args.full_info, args.dims.split(","))[: args.limit]
    indices = [int(i) for i in args.indices.split(",")]
    items = [(i, p) for i in indices for p in prompts]
    mine = [it for k, it in enumerate(items) if k % world == rank]
    todo = [(i, p) for i, p in mine if not os.path.exists(os.path.join(args.out_dir, f"{p}-{i}.mp4"))]
    out_dir = os.path.abspath(args.out_dir)
    log_dir = args.log_dir or os.path.join(os.path.dirname(os.path.dirname(out_dir)), "genlog", os.path.basename(out_dir))
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"gen_rank{rank}.jsonl")
    print(f"[rank{rank}] {len(prompts)} prompts x {len(indices)} indices = {len(items)} items; "
          f"mine {len(mine)}, todo {len(todo)}", flush=True)
    if not todo:
        return

    vae = AutoencoderKLWan.from_pretrained(args.model_path, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(args.model_path, vae=vae, torch_dtype=torch.bfloat16)
    prune_info = None
    if args.prune_dir:
        prune_info = load_pruned_transformer(pipe.transformer, args.prune_dir)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)

    for i, prompt in todo:
        path = os.path.join(args.out_dir, f"{prompt}-{i}.mp4")
        if os.path.exists(path):
            continue
        torch.cuda.synchronize()
        t0 = time.time()
        frames = pipe(
            prompt=prompt, negative_prompt=WAN_NEGATIVE_PROMPT, height=args.height, width=args.width,
            num_frames=args.num_frames, num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale, generator=torch.Generator("cuda").manual_seed(args.seed_base + i),
        ).frames[0]
        torch.cuda.synchronize()
        t_gen = time.time() - t0
        tmp = os.path.join(log_dir, f"tmp_rank{rank}.mp4")
        export_to_video(frames, tmp, fps=args.fps)
        os.replace(tmp, path)
        rec = dict(prompt=prompt, index=i, seconds=round(t_gen, 2), prune_dir=args.prune_dir,
                   method=(prune_info or {}).get("method", "dense"), sparsity=(prune_info or {}).get("sparsity", 0.0))
        with open(log_path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[rank{rank}] {t_gen:6.1f}s  idx{i}  {prompt[:70]}", flush=True)


if __name__ == "__main__":
    main()
