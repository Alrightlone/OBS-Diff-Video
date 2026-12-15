"""Structured pruning of Wan2.1-T2V (OBS-Diff vs L1).

Calibration is independent of the target sparsity (one module package: every
target layer is hooked in the same pass), so it runs once and the Hessians are
reused for every sparsity level:

  RANK=r WORLD_SIZE=8 CUDA_VISIBLE_DEVICES=r python prune_wan.py calib ...   (one per GPU)
  python prune_wan.py merge --hessian_dir ...
  python prune_wan.py prune --method obs --sparsity 0.25 --hessian_dir ... --out_dir ...
  python prune_wan.py prune --method l1  --sparsity 0.25 --out_dir ...
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from obs_diff_video import (
    TARGETS, collect_hessians, count_params_and_macs, load_hessians, prune_block, save_hessians,
    save_pruned, timestep_weights,
)


def latent_tokens(height, width, frames):
    # Wan VAE: 4x temporal, 8x spatial; patch (1, 2, 2)
    return ((frames - 1) // 4 + 1) * (height // 16) * (width // 16)


def calib(args):
    """One independent process per GPU (RANK / WORLD_SIZE from the environment, no collectives).
    Each rank saves its partial Hessians to <hessian_dir>/partial/rank<r>/ and exits; `merge`
    combines them. A finished rank is skipped on restart, so a crash only costs that rank."""
    from diffusers import AutoencoderKLWan, WanPipeline

    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    log = (lambda m: print(f"[rank{rank} {time.strftime('%H:%M:%S')}] {m}", flush=True))
    out = os.path.join(args.hessian_dir, "partial", f"rank{rank}")
    if os.path.exists(os.path.join(out, "done.json")):
        log(f"partial Hessians already in {out}, skipping")
        return

    prompts = [l.strip() for l in open(args.calib_file) if l.strip()][: args.num_samples]
    mine = prompts[rank::world]
    weights = timestep_weights(args.timestep_weight_strategy, args.num_inference_steps,
                               args.timestep_min_weight, args.timestep_max_weight)
    log(f"{len(mine)}/{len(prompts)} calibration prompts; timestep weights {np.round(weights, 3).tolist()}")

    vae = AutoencoderKLWan.from_pretrained(args.model_path, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(args.model_path, vae=vae, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)

    gen_kwargs = dict(height=args.height, width=args.width, num_frames=args.num_frames,
                      num_inference_steps=args.num_inference_steps, guidance_scale=args.guidance_scale)
    t0 = time.time()
    pruners = collect_hessians(pipe, mine, weights, gen_kwargs, seed=args.seed + rank * 1000, log=log)
    minutes = (time.time() - t0) / 60
    save_hessians(pruners, out)
    with open(os.path.join(out, "done.json"), "w") as f:
        json.dump(dict(rank=rank, world_size=world, prompts=mine, minutes=minutes), f, indent=1)
    log(f"local calibration done in {minutes:.1f} min, saved to {out}")


def merge(args):
    """H = sum_r H_r S_r / sum_r S_r per layer (H_r is rank r's weighted mean, S_r its total weight)."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    part = os.path.join(args.hessian_dir, "partial")
    ranks = sorted(os.listdir(part))
    done = [json.load(open(os.path.join(part, r, "done.json"))) for r in ranks]
    world = done[0]["world_size"]
    assert len(done) == world and sorted(d["rank"] for d in done) == list(range(world)), ranks
    blocks = sorted(f for f in os.listdir(os.path.join(part, ranks[0])) if f.endswith(".safetensors"))
    for fname in blocks:
        acc, tot = {}, {}
        for r in ranks:
            with safe_open(os.path.join(part, r, fname), "pt") as f:
                meta = f.metadata()
                for k in f.keys():
                    s = float(meta[k])
                    h = f.get_tensor(k).double() * s
                    acc[k] = acc[k] + h if k in acc else h
                    tot[k] = tot.get(k, 0.0) + s
        save_file({k: (acc[k] / tot[k]).float().contiguous() for k in acc},
                  os.path.join(args.hessian_dir, fname), metadata={k: str(tot[k]) for k in tot})
        print(f"merged {fname}", flush=True)
    weights = timestep_weights(args.timestep_weight_strategy, args.num_inference_steps,
                               args.timestep_min_weight, args.timestep_max_weight)
    meta = dict(vars(args), world_size=world, num_prompts=sum(len(d["prompts"]) for d in done),
                timestep_weights=weights.tolist(), rank_minutes=[d["minutes"] for d in done])
    with open(os.path.join(args.hessian_dir, "calib_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"merged {len(blocks)} blocks from {world} ranks into {args.hessian_dir}", flush=True)


@torch.no_grad()
def prune(args):
    from diffusers import WanTransformer3DModel

    transformer = WanTransformer3DModel.from_pretrained(args.model_path, subfolder="transformer",
                                                        torch_dtype=torch.bfloat16).to("cuda").eval()
    n_tok = latent_tokens(args.height, args.width, args.num_frames)
    p0, m0 = count_params_and_macs(transformer, n_tok)

    t0 = time.time()
    specs = {}
    for b, block in enumerate(transformer.blocks):
        hessians = load_hessians(args.hessian_dir, b) if args.method == "obs" else None
        specs[str(b)] = prune_block(block, b, args.sparsity, args.method, hessians,
                                    percdamp=args.percdamp, no_compensate=args.no_compensate)
        print(f"block {b:2d}: attn1 {len(specs[str(b)]['attn1'])} heads, attn2 {len(specs[str(b)]['attn2'])} heads, "
              f"ffn {len(specs[str(b)]['ffn'])} neurons kept", flush=True)
    p1, m1 = count_params_and_macs(transformer, n_tok)

    info = dict(method=args.method, sparsity=args.sparsity, percdamp=args.percdamp,
                no_compensate=args.no_compensate, hessian_dir=args.hessian_dir if args.method == "obs" else None,
                prune_minutes=(time.time() - t0) / 60,
                params_dense=p0, params_pruned=p1, block_macs_dense=m0, block_macs_pruned=m1,
                macs_tokens=n_tok, macs_reduction=1 - m1 / m0, params_reduction=1 - p1 / p0)
    if args.method == "obs":
        with open(os.path.join(args.hessian_dir, "calib_meta.json")) as f:
            info["calib"] = json.load(f)
    save_pruned(transformer, specs, args.out_dir, info)
    print(json.dumps({k: v for k, v in info.items() if k != "calib"}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calib", "merge", "prune"])
    ap.add_argument("--model_path")
    ap.add_argument("--hessian_dir")
    ap.add_argument("--out_dir")
    # calibration (defaults follow Wan2.1-T2V-1.3B inference: 480p, 81 frames, 50 steps, CFG 5)
    ap.add_argument("--calib_file", default="data/calib/gcc3m_train_first100.txt")
    ap.add_argument("--num_samples", type=int, default=32)
    ap.add_argument("--seed", type=int, default=24432)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--num_frames", type=int, default=81)
    ap.add_argument("--num_inference_steps", type=int, default=50)
    ap.add_argument("--guidance_scale", type=float, default=5.0)
    ap.add_argument("--timestep_weight_strategy", default="log_decrease",
                    choices=["uniform", "linear_increase", "linear_decrease", "log_increase", "log_decrease"])
    ap.add_argument("--timestep_min_weight", type=float, default=0.8)
    ap.add_argument("--timestep_max_weight", type=float, default=1.2)
    # pruning
    ap.add_argument("--method", choices=["obs", "l1"])
    ap.add_argument("--sparsity", type=float)
    ap.add_argument("--percdamp", type=float, default=0.01)
    ap.add_argument("--no_compensate", action="store_true")
    args = ap.parse_args()
    {"calib": calib, "merge": merge, "prune": prune}[args.cmd](args)


if __name__ == "__main__":
    main()
