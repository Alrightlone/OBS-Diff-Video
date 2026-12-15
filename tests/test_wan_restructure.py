"""Exactness checks for lib/wan_struct.py.  Run on a GPU:  python -m tests.test_wan_struct"""
import copy
import os
import tempfile

import torch
import torch.nn as nn
from diffusers import WanTransformer3DModel

from obs_diff_video import (
    _rms_keep, l1_scores, load_pruned_transformer, prune_block, restructure_attention, restructure_ffn,
    save_pruned,
)

torch.manual_seed(0)
DEV = "cuda"


def tiny_wan(dtype):
    return WanTransformer3DModel(
        patch_size=(1, 2, 2), num_attention_heads=4, attention_head_dim=32, in_channels=16, out_channels=16,
        text_dim=64, freq_dim=32, ffn_dim=256, num_layers=2, cross_attn_norm=True,
        qk_norm="rms_norm_across_heads", eps=1e-6, rope_max_seq_len=1024,
    ).to(DEV, dtype).eval()


def inputs(dtype):
    return dict(
        hidden_states=torch.randn(1, 16, 3, 8, 8, device=DEV, dtype=dtype),
        timestep=torch.tensor([500], device=DEV),
        encoder_hidden_states=torch.randn(1, 16, 64, device=DEV, dtype=dtype),
        return_dict=False,
    )


def run(model, x):
    with torch.no_grad():
        return model(**x)[0].float()


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def zero_heads(attn, heads, hd):
    for h in heads:
        attn.to_out[0].weight.data[:, h * hd:(h + 1) * hd] = 0


def naive_remove_heads(attn, keep_heads, hd):
    """What the SD3 code does: drop Q/K/V rows and normalize over surviving channels only."""
    idx = torch.cat([torch.arange(h * hd, (h + 1) * hd) for h in keep_heads]).to(DEV)
    for name in ("to_q", "to_k", "to_v"):
        old = getattr(attn, name)
        new = nn.Linear(old.in_features, len(idx), device=DEV, dtype=old.weight.dtype)
        new.weight.data, new.bias.data = old.weight.data[idx].clone(), old.bias.data[idx].clone()
        setattr(attn, name, new)
    o = attn.to_out[0]
    new = nn.Linear(len(idx), o.out_features, device=DEV, dtype=o.weight.dtype)
    new.weight.data, new.bias.data = o.weight.data[:, idx].clone(), o.bias.data.clone()
    attn.to_out[0] = new
    for name in ("norm_q", "norm_k"):
        old = getattr(attn, name)
        n = nn.RMSNorm(len(idx), eps=old.eps, device=DEV, dtype=old.weight.dtype)
        n.weight.data = old.weight.data[idx].clone()
        setattr(attn, name, n)
    attn.heads = len(keep_heads)


def test_rms_keep_matches_torch():
    for dtype in (torch.float32, torch.bfloat16):
        norm = nn.RMSNorm(1536, eps=1e-6, device=DEV, dtype=dtype)
        norm.weight.data.normal_(1, 0.1)
        x = torch.randn(2, 4096, 1536, device=DEV, dtype=dtype) * 3
        ref, ours = norm(x).float(), _rms_keep(x, norm, 1536, 1536).float()
        print(f"  rms_keep vs nn.RMSNorm [{dtype}]: max abs diff {(ref - ours).abs().max().item():.3e}")
        assert torch.equal(ref, ours)


def test_head_and_ffn_removal_exact():
    base = tiny_wan(torch.float32)
    hd, drop, keep = 32, [1, 3], [0, 2]
    x = inputs(torch.float32)

    masked = copy.deepcopy(base)
    for blk in masked.blocks:
        zero_heads(blk.attn1, drop, hd)
        zero_heads(blk.attn2, drop, hd)
        blk.ffn.net[2].weight.data[:, ::3] = 0
    ref = run(masked, x)

    pruned = copy.deepcopy(masked)
    for blk in pruned.blocks:
        restructure_attention(blk.attn1, keep)
        restructure_attention(blk.attn2, keep)
        restructure_ffn(blk.ffn, [j for j in range(256) if j % 3])
    err = rel(run(pruned, x), ref)

    naive = copy.deepcopy(masked)
    for blk in naive.blocks:
        naive_remove_heads(blk.attn1, keep, hd)
        naive_remove_heads(blk.attn2, keep, hd)
    err_naive = rel(run(naive, x), ref)
    print(f"  exact removal  rel err vs masked dense: {err:.3e}")
    print(f"  naive removal  rel err vs masked dense: {err_naive:.3e}   (SD3-style per-head assumption)")
    assert err < 1e-5, err
    assert err_naive > 100 * max(err, 1e-7)


def test_prune_block_and_roundtrip():
    for method in ("l1", "obs"):
        model = tiny_wan(torch.bfloat16)
        x = inputs(torch.bfloat16)
        specs = {}
        for b, blk in enumerate(model.blocks):
            hessians = None
            if method == "obs":
                hessians = {}
                for path, d in (("attn1.to_out.0", 128), ("attn2.to_out.0", 128), ("ffn.net.2", 256)):
                    X = torch.randn(4096, d, device=DEV) @ torch.randn(d, d, device=DEV)  # correlated features
                    hessians[path] = (2 * X.T @ X / 4096, 4096.0)
            specs[str(b)] = prune_block(blk, b, 0.5, method, hessians)
            assert blk.attn1.heads == 2 and blk.attn2.heads == 2 and blk.ffn.net[2].in_features == 128
        out = run(model, x)
        assert torch.isfinite(out).all()
        with tempfile.TemporaryDirectory() as d:
            save_pruned(model, specs, d, {"method": method})
            fresh = tiny_wan(torch.bfloat16)
            load_pruned_transformer(fresh, d)
            err = rel(run(fresh, x), out)
        print(f"  prune_block[{method}] + save/load roundtrip rel err: {err:.3e}")
        assert err == 0.0, err


def test_l1_scores_shapes():
    blk = tiny_wan(torch.float32).blocks[0]
    assert l1_scores(blk, "attn1", 32).shape == (4,)
    assert l1_scores(blk, "attn2", 32).shape == (4,)
    assert l1_scores(blk, "ffn", 32).shape == (256,)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            fn()
    print("ALL PASSED")
