"""Structured pruning of Wan2.1 (diffusers WanTransformer3DModel, diffusers>=0.35).

Pruned structures in every block, all at the same ratio:
  - attn1 heads (spatio-temporal self-attention)
  - attn2 heads (text cross-attention)
  - ffn hidden neurons
Saliency lives on the input columns of the consuming projection, as in OBS-Diff:
attn*.to_out.0 in groups of head_dim for heads, ffn.net.2 per neuron.

Wan normalizes Q/K with one RMSNorm over all heads jointly (qk_norm =
"rms_norm_across_heads"); SD3 normalizes per head. Removing a head's Q/K rows
would therefore rescale every surviving head. We keep the removed heads' Q/K
rows at the tail of to_q / to_k: they feed only the RMS statistic and never
enter attention, so surviving heads see exactly the dense computation. The
extra cost is the Q/K projection of the removed heads (~1% of a block at 480p,
where attention dominates); V, O and all attention FLOPs of removed heads go.
"""
import json
import math
import os
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from diffusers.models.attention_dispatch import dispatch_attention_fn
from safetensors.torch import load_file, save_file

from .solver import OBS_Diff_Structured

# (module path inside a block, prunable structure)
TARGETS = (("attn1.to_out.0", "attn1"), ("attn2.to_out.0", "attn2"), ("ffn.net.2", "ffn"))

WAN_NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
    "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，"
    "手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


def get_module_by_name(root, name):
    m = root
    for attr in name.split("."):
        m = m[int(attr)] if attr.isdigit() else getattr(m, attr)
    return m


def timestep_weights(strategy, num_steps, w_min=0.8, w_max=1.2):
    """Same schedules as main.py (step 0 = highest noise)."""
    if strategy == "uniform":
        return np.ones(num_steps)
    if strategy == "linear_increase":
        return np.linspace(w_min, w_max, num_steps)
    if strategy == "linear_decrease":
        return np.linspace(w_max, w_min, num_steps)
    log_inc = w_min + (w_max - w_min) / np.log(num_steps) * np.log(1 + np.arange(num_steps))
    if strategy == "log_increase":
        return log_inc
    if strategy == "log_decrease":
        return log_inc[::-1].copy()
    raise ValueError(strategy)


def n_pruned(total_groups, sparsity):
    """Group count removed at a given ratio; identical rounding to OBS_Diff_Structured.struct_prune."""
    return round(total_groups * sparsity)


# ----------------------------------------------------------------------------- pruned attention


def _rms_keep(x, norm, n_keep, full_dim):
    """torch.nn.RMSNorm over all full_dim channels of x, returning only the first n_keep."""
    xf = x.float()
    ms = xf.pow(2).sum(-1, keepdim=True) / full_dim
    # weight applied in fp32 before the cast: bit-identical to torch's rms_norm in bf16
    return (xf[..., :n_keep] * torch.rsqrt(ms + norm.eps) * norm.weight.float()).type_as(x)


def _apply_rotary_emb(hidden_states, freqs_cos, freqs_sin):
    x1, x2 = hidden_states.unflatten(-1, (-1, 2)).unbind(-1)
    cos = freqs_cos[..., 0::2]
    sin = freqs_sin[..., 1::2]
    out = torch.empty_like(hidden_states)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out.type_as(hidden_states)


class PrunedWanAttnProcessor:
    """WanAttnProcessor (T2V path) for an attention whose heads were partially removed."""

    _attention_backend = None

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, rotary_emb=None):
        assert attn.add_k_proj is None, "I2V added-KV path is not supported"
        ctx = hidden_states if encoder_hidden_states is None else encoder_hidden_states

        query = _rms_keep(attn.to_q(hidden_states), attn.norm_q, attn.n_keep, attn.full_dim)
        key = _rms_keep(attn.to_k(ctx), attn.norm_k, attn.n_keep, attn.full_dim)
        value = attn.to_v(ctx)

        query = query.unflatten(2, (attn.heads, -1))
        key = key.unflatten(2, (attn.heads, -1))
        value = value.unflatten(2, (attn.heads, -1))

        if rotary_emb is not None:
            query = _apply_rotary_emb(query, *rotary_emb)
            key = _apply_rotary_emb(key, *rotary_emb)

        hidden_states = dispatch_attention_fn(
            query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False,
            backend=self._attention_backend,
        )
        hidden_states = hidden_states.flatten(2, 3).type_as(query)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        return hidden_states


def _linear_like(weight, bias):
    lin = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None, device=weight.device, dtype=weight.dtype)
    lin.weight.data.copy_(weight)
    if bias is not None:
        lin.bias.data.copy_(bias)
    return lin


@torch.no_grad()
def restructure_attention(attn, keep_heads):
    """Physically remove heads not in keep_heads (indices into the dense heads)."""
    heads = attn.heads
    hd = attn.to_q.out_features // heads
    keep_heads = sorted(keep_heads)
    if len(keep_heads) == heads:
        return
    drop_heads = [h for h in range(heads) if h not in keep_heads]
    dev = attn.to_q.weight.device
    keep_idx = torch.cat([torch.arange(h * hd, (h + 1) * hd) for h in keep_heads]).to(dev)
    drop_idx = torch.cat([torch.arange(h * hd, (h + 1) * hd) for h in drop_heads]).to(dev)
    qk_order = torch.cat([keep_idx, drop_idx])

    attn.to_q = _linear_like(attn.to_q.weight[qk_order], attn.to_q.bias[qk_order])
    attn.to_k = _linear_like(attn.to_k.weight[qk_order], attn.to_k.bias[qk_order])
    attn.to_v = _linear_like(attn.to_v.weight[keep_idx], attn.to_v.bias[keep_idx])
    attn.to_out[0] = _linear_like(attn.to_out[0].weight[:, keep_idx], attn.to_out[0].bias)
    for name in ("norm_q", "norm_k"):
        old = getattr(attn, name)
        new = nn.RMSNorm(len(keep_idx), eps=old.eps, elementwise_affine=True, device=dev, dtype=old.weight.dtype)
        new.weight.data.copy_(old.weight[keep_idx])
        setattr(attn, name, new)

    attn.full_dim = heads * hd
    attn.n_keep = len(keep_idx)
    attn.heads = len(keep_heads)
    attn.inner_dim = attn.n_keep
    attn.set_processor(PrunedWanAttnProcessor())


@torch.no_grad()
def restructure_ffn(ffn, keep_neurons):
    keep = torch.tensor(sorted(keep_neurons), device=ffn.net[2].weight.device)
    if len(keep) == ffn.net[2].in_features:
        return
    up = ffn.net[0].proj
    ffn.net[0].proj = _linear_like(up.weight[keep], up.bias[keep])
    ffn.net[2] = _linear_like(ffn.net[2].weight[:, keep], ffn.net[2].bias)


def restructure_block(block, spec):
    restructure_attention(block.attn1, spec["attn1"])
    restructure_attention(block.attn2, spec["attn2"])
    restructure_ffn(block.ffn, spec["ffn"])


# ----------------------------------------------------------------------------- saliency


def l1_scores(block, struct, head_dim):
    """Group L1 norm of every weight that belongs to a structure (biases and norms excluded).

    Head h: rows of to_q/to_k/to_v and columns of to_out.0 for that head.
    Neuron j: row j of ffn.net.0.proj and column j of ffn.net.2.
    Lower score = pruned first.
    """
    if struct == "ffn":
        up = block.ffn.net[0].proj.weight.float().abs().sum(1)
        down = block.ffn.net[2].weight.float().abs().sum(0)
        return up + down
    attn = getattr(block, struct)
    per_dim = (
        attn.to_q.weight.float().abs().sum(1)
        + attn.to_k.weight.float().abs().sum(1)
        + attn.to_v.weight.float().abs().sum(1)
        + attn.to_out[0].weight.float().abs().sum(0)
    )
    return per_dim.view(-1, head_dim).sum(1)


@torch.no_grad()
def prune_block(block, block_idx, sparsity, method, hessians=None, percdamp=0.01, no_compensate=False):
    """Prune one block in place; returns the kept-structure spec."""
    head_dim = block.attn1.to_q.out_features // block.attn1.heads
    spec = {}
    for path, struct in TARGETS:
        layer = get_module_by_name(block, path)
        groupsize = 1 if struct == "ffn" else head_dim
        n_groups = layer.in_features // groupsize
        k = n_pruned(n_groups, sparsity)
        if method == "l1":
            pruned = l1_scores(block, struct, head_dim).argsort()[:k].tolist()
        elif method == "obs":
            H, sum_weight = hessians[path]
            pruner = OBS_Diff_Structured(layer, block_idx, SimpleNamespace(no_compensate=no_compensate))
            pruner.H = H.to(layer.weight.device, torch.float32)
            pruner.sum_weight = sum_weight
            cols = pruner.struct_prune(sparsity=sparsity, headsize=groupsize, percdamp=percdamp)
            pruned = sorted({c // groupsize for c in cols.tolist()})
            pruner.free()
        else:
            raise ValueError(method)
        assert len(pruned) == k, (path, len(pruned), k)
        spec[struct] = [g for g in range(n_groups) if g not in set(pruned)]
    restructure_block(block, spec)
    return spec


# ----------------------------------------------------------------------------- calibration


class _StepCounter:
    def __init__(self):
        self.step = 0

    def callback(self, pipe, step, timestep, callback_kwargs):
        self.step += 1
        return callback_kwargs


@torch.no_grad()
def collect_hessians(pipe, prompts, weights, gen_kwargs, seed=0, log=print):
    """Run the dense pipeline over prompts and accumulate H = 2 * sum_t w_t X_t X_t^T / sum_t w_t n_t
    for every target layer, with the OBS_Diff_Structured running estimator. Returns {(block, path): pruner}."""
    counter = _StepCounter()
    pruners, hooks = {}, []
    for b, block in enumerate(pipe.transformer.blocks):
        for path, _ in TARGETS:
            layer = get_module_by_name(block, path)
            pruner = OBS_Diff_Structured(layer, b, SimpleNamespace(no_compensate=False))
            pruners[(b, path)] = pruner

            def hook(module, inp, out, pruner=pruner):
                w = float(weights[counter.step])
                x = inp[0].data
                pruner.add_batch(x * math.sqrt(w), None, w * x.shape[0])

            hooks.append(layer.register_forward_hook(hook))
    try:
        for i, prompt in enumerate(prompts):
            counter.step = 0
            pipe(
                prompt=prompt,
                negative_prompt=WAN_NEGATIVE_PROMPT,
                output_type="latent",
                callback_on_step_end=counter.callback,
                callback_on_step_end_tensor_inputs=["latents"],
                generator=torch.Generator("cuda").manual_seed(seed + i),
                **gen_kwargs,
            )
            log(f"calib {i + 1}/{len(prompts)} done: {prompt[:80]}")
    finally:
        for h in hooks:
            h.remove()
    return pruners


def save_hessians(pruners, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    blocks = sorted({b for b, _ in pruners})
    for b in blocks:
        tensors, meta = {}, {}
        for path, _ in TARGETS:
            p = pruners[(b, path)]
            tensors[path] = p.H.detach().cpu().contiguous()
            meta[path] = float(p.sum_weight)
        save_file(tensors, os.path.join(out_dir, f"block{b:02d}.safetensors"), metadata={k: str(v) for k, v in meta.items()})


def load_hessians(in_dir, block_idx):
    from safetensors import safe_open

    path = os.path.join(in_dir, f"block{block_idx:02d}.safetensors")
    with safe_open(path, "pt") as f:
        meta = f.metadata()
        return {k: (f.get_tensor(k), float(meta[k])) for k in f.keys()}


# ----------------------------------------------------------------------------- save / load


def save_pruned(transformer, specs, out_dir, info):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "prune_spec.json"), "w") as f:
        json.dump({"info": info, "blocks": specs}, f)
    state = {k: v.detach().cpu().contiguous() for k, v in transformer.state_dict().items()}
    save_file(state, os.path.join(out_dir, "transformer.safetensors"))


def _resolve_pruned(prune_dir, subfolder=None):
    """Local directory, or a Hugging Face repo id (optionally with a subfolder)."""
    rel = f"{subfolder}/" if subfolder else ""
    spec_path = os.path.join(prune_dir, rel + "prune_spec.json")
    weight_path = os.path.join(prune_dir, rel + "transformer.safetensors")
    if os.path.exists(spec_path) and os.path.exists(weight_path):
        return spec_path, weight_path
    from huggingface_hub import hf_hub_download
    return (hf_hub_download(prune_dir, rel + "prune_spec.json"),
            hf_hub_download(prune_dir, rel + "transformer.safetensors"))


def load_pruned_transformer(transformer, prune_dir, subfolder=None):
    """Rebuild a dense WanTransformer3DModel at the pruned shapes, then load the checkpoint.

    prune_dir is either a local directory holding prune_spec.json + transformer.safetensors, or a
    Hugging Face repo id such as "Alrightlone/OBS-Diff-Video" with subfolder="obs_s15".

    Loading the state dict directly is not possible: the blocks have to be restructured to the
    pruned shapes first, so the parameter shapes match.
    """
    spec_path, weight_path = _resolve_pruned(prune_dir, subfolder)
    with open(spec_path) as f:
        spec = json.load(f)
    for b, block_spec in spec["blocks"].items():
        restructure_block(transformer.blocks[int(b)], block_spec)
    transformer.load_state_dict(load_file(weight_path), strict=True)
    return spec["info"]


def count_params_and_macs(transformer, num_tokens, text_tokens=512):
    """Per-forward MACs of the transformer blocks (linear layers + attention matmuls)."""
    params = sum(p.numel() for p in transformer.parameters())
    macs = 0
    for block in transformer.blocks:
        for lin in (m for m in block.modules() if isinstance(m, nn.Linear)):
            is_text_kv = lin is block.attn2.to_k or lin is block.attn2.to_v
            macs += lin.in_features * lin.out_features * (text_tokens if is_text_kv else num_tokens)
        for attn, kv_len in ((block.attn1, num_tokens), (block.attn2, text_tokens)):
            d = attn.to_v.out_features
            macs += 2 * num_tokens * kv_len * d  # QK^T and AV
    return params, macs
