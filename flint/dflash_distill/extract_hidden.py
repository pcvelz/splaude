#!/usr/bin/env python3
"""
Extract exact on-policy target hidden-state taps (layers [20, 24, 28, 32, 36]
attn_hyper_connection mixed outputs) and top-16 target logits from
Qwen4-35B-A3B-Q4X-min in MLX for DFlash2 distillation.

Also exports Q4X-min's exact frozen embed_tokens + lm_head weights so DFlash2
training runs in ~5 GB RAM without loading the 35B target model.
"""
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import mlx.core as mx

MODEL_DIR = "./models/Qwen4-35B-A3B-Q4X-min"
DISTILL_DIR = Path(".")
DATA_JSONL = DISTILL_DIR / "onpolicy_data.jsonl"
CACHE_DIR = DISTILL_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

TAP_LAYER_IDS = [20, 24, 28, 32, 36]  # target_layer_ids=[19,23,27,31,35] -> next layer's attn_hc mixed!
TOP_K = 16


def export_target_io(lm):
    """Save exact frozen embed_tokens & lm_head quantized parameters for lightweight training."""
    io_path = CACHE_DIR / "target_io.safetensors"
    meta_path = CACHE_DIR / "target_io_meta.json"
    if io_path.exists() and meta_path.exists():
        return
    emb = lm.model.embed_tokens
    head = lm.lm_head
    tensors = {}
    meta = {}
    for prefix, mod in [("embed_tokens", emb), ("lm_head", head)]:
        tensors[f"{prefix}.weight"] = mod.weight
        info = {
            "quantized": hasattr(mod, "scales") and mod.scales is not None,
            "bits": int(getattr(mod, "bits", 16)),
            "group_size": int(getattr(mod, "group_size", 0)),
            "mode": str(getattr(mod, "mode", "affine")),
            "embed_scale": float(getattr(mod, "embed_scale", 1.0)),
        }
        if info["quantized"]:
            tensors[f"{prefix}.scales"] = mod.scales
            if hasattr(mod, "biases") and mod.biases is not None:
                tensors[f"{prefix}.biases"] = mod.biases
        meta[prefix] = info
    mx.eval(tensors)
    mx.save_safetensors(str(io_path), tensors)
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"Exported frozen target embed_tokens + lm_head -> {io_path} ({meta})", flush=True)


def run_prefill_taps(lm, full_ids, prompt_len, chunk_size=512):
    """Run exact chunked prefill on Q4X-min and return BF16 taps [T, 10240] + top-16 logits on completion."""
    cache = lm.make_cache()
    T = len(full_ids)
    all_taps = []
    all_top_ids = []
    all_top_vals = []
    # We need logits for positions [prompt_len - 1, T - 1] (predicting tokens prompt_len .. T-1, plus last)
    logit_start = max(0, prompt_len - 1)

    for s in range(0, T, chunk_size):
        e = min(T, s + chunk_size)
        inp = mx.array([full_ids[s:e]], dtype=mx.int32)
        h = mx.tile(lm.model.embed_tokens(inp), (1, 1, lm.args.hc_count))
        chunk_taps = []
        for idx, (layer, lcache) in enumerate(zip(lm.model.layers, cache)):
            lmask = None if layer.is_linear else "causal"
            if idx == 1:
                h = h + layer.ple(h, inp, lcache, lmask)
            mixed, h_in, inj = layer.attn_hyper_connection(h)
            if idx in TAP_LAYER_IDS:
                chunk_taps.append(mixed[0].astype(mx.bfloat16))  # [chunk_len, 2048]
            if layer.is_linear:
                branch = layer.linear_attn(mixed, mask=lmask, cache=lcache)
            else:
                branch = layer.self_attn(mixed, mask=lmask, cache=lcache, position_ids=None)
            h = h_in + (branch[..., None, :] * inj[..., None]).reshape(*h_in.shape)
            mixed_m, h_in_m, inj_m = layer.mlp_hyper_connection(h)
            moe_out = layer.mlp(mixed_m)
            h = h_in_m + (moe_out[..., None, :] * inj_m[..., None]).reshape(*h_in_m.shape)

        taps_c = mx.concatenate(chunk_taps, axis=-1)  # [chunk_len, 10240] bf16
        all_taps.append(taps_c)

        # Compute lm_head ONLY on slice overlapping [logit_start, T)
        if e > logit_start:
            local_s = max(0, logit_start - s)
            fm = lm.model.hyper_connection_mixer(h[:, local_s:, :])
            logits = lm.lm_head(fm)[0].astype(mx.float32)  # [n_pos, vocab]
            # Extract top-K sorted descending
            part_idx = mx.argpartition(logits, -TOP_K, axis=-1)[:, -TOP_K:]
            part_val = mx.take_along_axis(logits, part_idx, axis=-1)
            order = mx.argsort(-part_val, axis=-1)
            top_ids = mx.take_along_axis(part_idx, order, axis=-1).astype(mx.int32)
            top_vals = mx.take_along_axis(part_val, order, axis=-1).astype(mx.float16)
            mx.eval(taps_c, top_ids, top_vals)
            all_top_ids.append(top_ids)
            all_top_vals.append(top_vals)
        else:
            mx.eval(taps_c)
        mx.eval([x.state for x in cache if x is not None])

    taps = mx.concatenate(all_taps, axis=0)  # [T, 10240] bf16
    top_ids = mx.concatenate(all_top_ids, axis=0)  # [T - logit_start, 16] int32
    top_vals = mx.concatenate(all_top_vals, axis=0)  # [T - logit_start, 16] float16
    mx.eval(taps, top_ids, top_vals)
    return taps, top_ids, top_vals, logit_start


def main():
    from omlx.patches.mlx_vlm_qwen4_exp_compat import configure_qwen4_exp_runtime
    from mlx_vlm.utils import load_model
    from transformers import AutoTokenizer

    records = [json.loads(l) for l in DATA_JSONL.read_text().splitlines() if l.strip()]
    print(f"Loaded {len(records)} on-policy records from {DATA_JSONL}", flush=True)

    t0 = time.perf_counter()
    mode = configure_qwen4_exp_runtime(MODEL_DIR, mode="mmap", mtp_enabled=False)
    model = load_model(Path(MODEL_DIR), lazy=False)
    mx.eval(model.parameters())
    lm = model.language_model
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    print(f"Loaded Q4X-min ({mode}) in {time.perf_counter()-t0:.1f}s | active={mx.get_active_memory()/1e9:.2f} GB", flush=True)

    export_target_io(lm)

    manifest = []
    t_start = time.perf_counter()
    total_match = 0
    total_comp = 0
    skipped = 0

    for i, rec in enumerate(records):
        rid = rec["id"]
        out_file = CACHE_DIR / f"{rid}.safetensors"
        prompt_str = tok.apply_chat_template(
            [{"role": "user", "content": rec["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt_ids = tok.encode(prompt_str, add_special_tokens=False)
        comp_ids = tok.encode(rec["completion"], add_special_tokens=False)
        if len(comp_ids) < 24:
            skipped += 1
            continue
        # Cap total length at 2560 (keeps context well within DFlash2's 2048 sliding window + completion)
        if len(prompt_ids) + len(comp_ids) > 2560:
            max_p = 2560 - len(comp_ids)
            prompt_ids = prompt_ids[-max_p:]
        full_ids = prompt_ids + comp_ids
        prompt_len = len(prompt_ids)

        entry = {
            "id": rid,
            "domain": rec["domain"],
            "split": rec["split"],
            "temp": rec["temp"],
            "prompt_len": prompt_len,
            "total_len": len(full_ids),
            "comp_len": len(comp_ids),
            "file": str(out_file),
        }
        if out_file.exists():
            manifest.append(entry)
            continue

        taps, top_ids, top_vals, logit_start = run_prefill_taps(lm, full_ids, prompt_len)
        # Check on-policy argmax alignment: top_ids[0..comp_len-1, 0] predicts comp_ids[0..comp_len-1]
        pred_top1 = np.array(top_ids[: len(comp_ids), 0])
        comp_arr = np.array(comp_ids, dtype=np.int32)
        match = int((pred_top1 == comp_arr).sum())
        if rec["temp"] == 0.0:
            total_match += match
            total_comp += len(comp_ids)

        mx.save_safetensors(
            str(out_file),
            {
                "tokens": mx.array(full_ids, dtype=mx.int32),
                "taps": taps,  # [T, 10240] bf16
                "top_ids": top_ids,  # [T - logit_start, 16] int32
                "top_vals": top_vals,  # [T - logit_start, 16] float16
                "meta": mx.array([prompt_len, logit_start], dtype=mx.int32),
            },
        )
        manifest.append(entry)
        mx.clear_cache()

        if (i + 1) % 10 == 0 or (i + 1) == len(records):
            el = time.perf_counter() - t_start
            align = 100.0 * total_match / max(total_comp, 1)
            print(
                f"  [{i+1:3d}/{len(records)}] {rid} (T={len(full_ids)}, comp={len(comp_ids)}) "
                f"| greedy_top1_match={align:.1f}% | {el:.1f}s ({(i+1)/el:.2f} seq/s)",
                flush=True,
            )

    (CACHE_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"DONE! Saved {len(manifest)} sequences (skipped {skipped}) -> {CACHE_DIR / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
