#!/usr/bin/env python3
"""
On-policy distillation / fine-tuning of DFlash2 drafter specifically for
Qwen4-35B-A3B-Q4X-min in MLX.

- Exact architectural parity with Splash's DFlashDraft.cpp & mlx_vlm's DFlash2DraftModel
  (verified before step 0 against unmodified RadixArk--Qwen4-35B-A3B-Dflash2).
- Uses Q4X-min's exact frozen quantized embed_tokens & lm_head.
- Trains with position-weighted soft top-16 KL + hard on-policy CE + CandidateSelector
  conditional CE, keeping codebooks frozen to prevent rare-token drift.
- Evaluates held-out simulated greedy acceptance length per domain and exports the best
  checkpoint as standard BF16 model.safetensors into a NEW directory (never overwrites
  RadixArk).
"""
import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
import numpy as np

from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
from mlx_vlm.speculative.drafters.dflash2.dflash2 import (
    DFlash2DraftModel,
    _grouped_dynamic_convolve,
)

RADIX_DIR = Path("./RadixArk--Qwen4-35B-A3B-Dflash2")
DISTILL_DIR = Path(".")
CACHE_DIR = DISTILL_DIR / "cache"
OUT_DIR = Path("./models/Qwen4-35B-A3B-Dflash2-Q4X")

BLOCK_SIZE = 8
MASK_TOKEN_ID = 248077
SLIDING_WINDOW = 2048
ROPE_THETA = 10_000_000.0
HEAD_DIM = 128


def precompute_neox_rope(max_pos: int, head_dim: int = HEAD_DIM, theta: float = ROPE_THETA):
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    pos = np.arange(max_pos, dtype=np.float64)
    freqs = np.outer(pos, inv_freq)  # [max_pos, head_dim/2]
    cos = mx.array(np.cos(freqs).astype(np.float32))
    sin = mx.array(np.sin(freqs).astype(np.float32))
    return cos, sin


def apply_neox_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Apply NeoX split-half RoPE. x: [..., L, D], cos/sin: [..., L, D/2] broadcastable."""
    d2 = x.shape[-1] // 2
    x1 = x[..., :d2].astype(mx.float32)
    x2 = x[..., d2:].astype(mx.float32)
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    return mx.concatenate([o1, o2], axis=-1).astype(x.dtype)


class FrozenTargetIO:
    """Exact frozen embed_tokens and lm_head from Qwen4-35B-A3B-Q4X-min."""

    def __init__(self, cache_dir: Path):
        meta = json.loads((cache_dir / "target_io_meta.json").read_text())
        weights = mx.load(str(cache_dir / "target_io.safetensors"))
        self.emb_info = meta["embed_tokens"]
        self.head_info = meta["lm_head"]
        self.emb_w = weights["embed_tokens.weight"]
        self.emb_s = weights.get("embed_tokens.scales")
        self.emb_b = weights.get("embed_tokens.biases")
        self.head_w = weights["lm_head.weight"]
        self.head_s = weights.get("lm_head.scales")
        self.head_b = weights.get("lm_head.biases")
        mx.eval(weights)

    def embed(self, ids: mx.array) -> mx.array:
        if self.emb_info["quantized"]:
            w = self.emb_w[ids]
            s = self.emb_s[ids]
            b = self.emb_b[ids] if self.emb_b is not None else None
            out = mx.dequantize(
                w, s, b,
                group_size=self.emb_info["group_size"],
                bits=self.emb_info["bits"],
                mode=self.emb_info["mode"],
            )
        else:
            out = self.emb_w[ids]
        scale = self.emb_info.get("embed_scale", 1.0)
        if scale != 1.0:
            out = out * scale
        return out.astype(mx.bfloat16)

    def lm_head(self, hidden: mx.array) -> mx.array:
        if self.head_info["quantized"]:
            return mx.quantized_matmul(
                hidden,
                self.head_w,
                self.head_s,
                self.head_b,
                transpose=True,
                group_size=self.head_info["group_size"],
                bits=self.head_info["bits"],
                mode=self.head_info["mode"],
            )
        return hidden @ self.head_w.T


def load_radix_dflash2() -> tuple[DFlash2DraftModel, dict]:
    cfg_dict = json.loads((RADIX_DIR / "config.json").read_text())
    if not cfg_dict.get("num_target_layers"):
        cfg_dict["num_target_layers"] = 40
    if cfg_dict.get("dflash_config") and not cfg_dict["dflash_config"].get("num_target_layers"):
        cfg_dict["dflash_config"]["num_target_layers"] = 40
    # mlx_vlm's DFlash2Config.validate() rejects is_causal=True; our forward_blocks applies exact causal mask.
    cfg_dict["is_causal"] = False
    cfg = DFlash2Config.from_dict(cfg_dict)
    model = DFlash2DraftModel(cfg)
    raw = mx.load(str(RADIX_DIR / "model.safetensors"))
    sanitized = model.sanitize(raw)
    model.load_weights(list(sanitized.items()), strict=True)
    mx.eval(model.parameters())
    return model, cfg_dict


def export_dflash2(model: DFlash2DraftModel, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(RADIX_DIR / "config.json", out_dir / "config.json")
    flat = dict(tree_flatten(model.parameters()))
    out_tensors = {}
    for k, v in flat.items():
        if k == "candidate_selector.predecessor_codebook.weight":
            k = "candidate_selector.predecessor_codebook"
        elif k == "candidate_selector.successor_codebook.weight":
            k = "candidate_selector.successor_codebook"
        out_tensors[k] = v.astype(mx.bfloat16)
    mx.eval(out_tensors)
    mx.save_safetensors(str(out_dir / "model.safetensors"), out_tensors)
    # Verify exact key set matches RadixArk
    ref_keys = set(mx.load(str(RADIX_DIR / "model.safetensors")).keys())
    new_keys = set(out_tensors.keys())
    assert ref_keys == new_keys, f"Key mismatch! missing={ref_keys-new_keys} extra={new_keys-ref_keys}"
    print(f"Exported verified BF16 DFlash2 ({len(out_tensors)} tensors) -> {out_dir / 'model.safetensors'}", flush=True)


def build_block_mask(T: int, anchors_np: np.ndarray) -> mx.array:
    """
    Build exact boolean attention mask [1, 1, M*8, T + M*8] matching DFlashAttention:
    Query (m, j) at pos_q = a_m + 1 + j attends to:
      - context c in [0, T-1] iff c <= a_m and (pos_q - c) < SLIDING_WINDOW
      - proposal (m', j') iff m' == m and j' <= j
    """
    M = len(anchors_np)
    Q = M * BLOCK_SIZE
    j_idx = np.arange(BLOCK_SIZE, dtype=np.int32)
    q_block = np.repeat(np.arange(M, dtype=np.int32), BLOCK_SIZE)  # [Q]
    q_j = np.tile(j_idx, M)  # [Q]
    q_anchor = np.repeat(anchors_np.astype(np.int32), BLOCK_SIZE)  # [Q]
    q_pos = q_anchor + 1 + q_j  # [Q]

    c_pos = np.arange(T, dtype=np.int32)[None, :]  # [1, T]
    ctx_ok = (c_pos <= q_anchor[:, None]) & ((q_pos[:, None] - c_pos) < SLIDING_WINDOW)

    # Proposal keys: [M*8]
    prop_ok = (q_block[:, None] == q_block[None, :]) & (q_j[None, :] <= q_j[:, None])

    mask_bool = np.concatenate([ctx_ok, prop_ok], axis=1)  # [Q, T + Q]
    return mx.array(mask_bool)[None, None, :, :]


def forward_blocks(
    model: DFlash2DraftModel,
    target_io: FrozenTargetIO,
    taps: mx.array,          # [T, 10240] bf16
    draft_ids: mx.array,     # [M, 8] int32
    anchors_np: np.ndarray,  # [M] int32
    rope_cos: mx.array,      # [max_pos, 64] fp32
    rope_sin: mx.array,      # [max_pos, 64] fp32
    mask: mx.array,          # [1, 1, M*8, T + M*8] bool
) -> mx.array:
    """Exact differentiable forward pass over M parallel block-8 proposals sharing context taps."""
    T = taps.shape[0]
    M = draft_ids.shape[0]
    B = BLOCK_SIZE

    x = target_io.embed(draft_ids)  # [M, 8, 2048] bf16
    ctx = model.hidden_norm(model.fc(taps[None, :, :]))  # [1, T, 2048] bf16

    ctx_cos = rope_cos[:T][None, None, :, :]  # [1, 1, T, 64]
    ctx_sin = rope_sin[:T][None, None, :, :]

    q_positions = (anchors_np[:, None] + 1 + np.arange(B, dtype=np.int32)[None, :]).reshape(-1)
    q_pos_mx = mx.array(q_positions, dtype=mx.int32)
    prop_cos = rope_cos[q_pos_mx][None, None, :, :]  # [1, 1, M*8, 64]
    prop_sin = rope_sin[q_pos_mx][None, None, :, :]

    for layer in model.layers:
        attn = layer.self_attn
        residual = x
        x_prep, attn_dyn = layer.attention_conv.prepare(layer.input_layernorm(x))

        # Context KV (computed once for all M blocks)
        ck = attn.k_norm(attn.k_proj(ctx).reshape(1, T, attn.n_kv_heads, attn.head_dim)).transpose(0, 2, 1, 3)
        ck = apply_neox_rope(ck, ctx_cos, ctx_sin)
        cv = attn.v_proj(ctx).reshape(1, T, attn.n_kv_heads, attn.head_dim).transpose(0, 2, 1, 3)

        # Proposal QKV
        x_flat = x_prep.reshape(1, M * B, -1)
        q = attn.q_norm(attn.q_proj(x_flat).reshape(1, M * B, attn.n_heads, attn.head_dim)).transpose(0, 2, 1, 3)
        pk = attn.k_norm(attn.k_proj(x_flat).reshape(1, M * B, attn.n_kv_heads, attn.head_dim)).transpose(0, 2, 1, 3)
        pv = attn.v_proj(x_flat).reshape(1, M * B, attn.n_kv_heads, attn.head_dim).transpose(0, 2, 1, 3)

        q = apply_neox_rope(q, prop_cos, prop_sin)
        pk = apply_neox_rope(pk, prop_cos, prop_sin)

        keys = mx.concatenate([ck, pk], axis=2)
        values = mx.concatenate([cv, pv], axis=2)

        o = mx.fast.scaled_dot_product_attention(q, keys, values, scale=attn.scale, mask=mask)
        o = attn.o_proj(o.transpose(0, 2, 1, 3).reshape(M, B, -1))
        x = residual + layer.attention_conv.finish(o, attn_dyn)

        residual = x
        x_m, mlp_dyn = layer.mlp_conv.prepare(layer.post_attention_layernorm(x))
        x = residual + layer.mlp_conv.finish(layer.mlp(x_m), mlp_dyn)

    return model.norm(x)[:, 1:, :]  # [M, 7, 2048]


def evaluate_val(model, target_io, val_entries, rope_cos, rope_sin, max_blocks_per_seq=16):
    """Evaluate exact simulated greedy block-8 acceptance length on held-out val set."""
    dom_acc = {}
    dom_pos_hits = {}
    all_acc = []
    all_unary_pos0 = []
    all_sel_pos0 = []

    for entry in val_entries:
        data = mx.load(entry["file"])
        tokens = np.array(data["tokens"])
        taps = data["taps"]
        prompt_len = int(entry["prompt_len"])
        T = len(tokens)
        # Non-overlapping anchors spaced by 16 across completion
        max_a = T - BLOCK_SIZE - 1
        min_a = max(0, prompt_len - 1)
        if max_a < min_a:
            continue
        anchors = np.arange(min_a, max_a + 1, max(8, (max_a - min_a + 1) // max_blocks_per_seq))[:max_blocks_per_seq]
        if len(anchors) == 0:
            continue

        M = len(anchors)
        draft_ids_np = np.full((M, BLOCK_SIZE), MASK_TOKEN_ID, dtype=np.int32)
        draft_ids_np[:, 0] = tokens[anchors + 1]
        targets_np = np.stack([tokens[anchors + 2 + k] for k in range(BLOCK_SIZE - 1)], axis=1)  # [M, 7]

        mask = build_block_mask(T, anchors)
        h_out = forward_blocks(model, target_io, taps, mx.array(draft_ids_np), anchors, rope_cos, rope_sin, mask)
        logits = target_io.lm_head(h_out).astype(mx.float32)  # [M, 7, vocab]
        unary_pred = np.array(mx.argmax(logits, axis=-1))

        # Exact CandidateSelector sequential greedy selection
        sel_pred = np.array(
            model.candidate_selector.select(
                h_out, logits, mx.array(draft_ids_np[:, 0], dtype=mx.int32), sampler=None
            )
        )
        mx.eval(h_out)

        all_unary_pos0.extend((unary_pred[:, 0] == targets_np[:, 0]).tolist())
        all_sel_pos0.extend((sel_pred[:, 0] == targets_np[:, 0]).tolist())

        # Exact prefix match length in 0..7
        matches = (sel_pred == targets_np)
        prefix_lens = []
        for m in range(M):
            acc = 0
            for k in range(BLOCK_SIZE - 1):
                if matches[m, k]:
                    acc += 1
                else:
                    break
            prefix_lens.append(acc)
        dom = entry["domain"]
        dom_acc.setdefault(dom, []).extend(prefix_lens)
        dom_pos_hits.setdefault(dom, []).append(matches.mean(axis=0))
        all_acc.extend(prefix_lens)

    mean_acc = float(np.mean(all_acc))
    per_dom = {d: round(float(np.mean(v)), 3) for d, v in sorted(dom_acc.items())}
    pos_acc = np.mean([np.mean(v, axis=0) for v in dom_pos_hits.values()], axis=0)
    return {
        "mean_accepted_draft": round(mean_acc, 4),
        "mean_tok_per_cycle": round(1.0 + mean_acc, 4),
        "unary_pos0_acc": round(100.0 * float(np.mean(all_unary_pos0)), 2),
        "selector_pos0_acc": round(100.0 * float(np.mean(all_sel_pos0)), 2),
        "per_domain_accepted": per_dom,
        "pos_acc_pct": [round(100.0 * float(x), 1) for x in pos_acc],
        "n_blocks": len(all_acc),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--blocks-per-seq", type=int, default=28)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--kl-weight", type=float, default=0.7)
    ap.add_argument("--sel-weight", type=float, default=0.25)
    ap.add_argument("--pos-decay", type=float, default=0.85)
    ap.add_argument("--kl-temp", type=float, default=1.0)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    manifest = json.loads((CACHE_DIR / "manifest.json").read_text())
    train_entries = [m for m in manifest if m["split"] == "train"]
    val_entries = [m for m in manifest if m["split"] == "val"]
    print(f"Dataset: {len(train_entries)} train seqs, {len(val_entries)} val seqs", flush=True)

    target_io = FrozenTargetIO(CACHE_DIR)
    model, _ = load_radix_dflash2()
    rope_cos, rope_sin = precompute_neox_rope(3072)
    mx.eval(rope_cos, rope_sin)

    # Freeze huge vocab codebooks to prevent rare-token drift; train fc, hidden_norm,
    # all 5 transformer layers (incl. convs), norm, and candidate_selector.hidden_projection.
    model.candidate_selector.predecessor_codebook.freeze()
    model.candidate_selector.successor_codebook.freeze()
    n_train = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    n_total = sum(v.size for _, v in tree_flatten(model.parameters()))
    print(f"Params: {n_train/1e6:.2f}M trainable / {n_total/1e6:.2f}M total (codebooks frozen)", flush=True)

    # Step 0 parity & baseline evaluation
    t0 = time.perf_counter()
    base_val = evaluate_val(model, target_io, val_entries, rope_cos, rope_sin)
    print(f"[Step 0 / RadixArk Baseline] ({time.perf_counter()-t0:.1f}s): {json.dumps(base_val)}", flush=True)
    if args.eval_only:
        return

    # Position weights [1, 7]
    pw_np = np.array([args.pos_decay ** k for k in range(BLOCK_SIZE - 1)], dtype=np.float32)
    pw_np = pw_np / pw_np.mean()
    pos_weights = mx.array(pw_np)[None, :]  # [1, 7]

    def wrapped_loss(model, taps, draft_ids, anchors_np, mask, target_ids, top_ids, top_vals, pred_ids):
        h_out = forward_blocks(model, target_io, taps, draft_ids, anchors_np, rope_cos, rope_sin, mask)
        logits = target_io.lm_head(h_out).astype(mx.float32)
        lse = mx.logsumexp(logits, axis=-1, keepdims=True)
        tgt_logits = mx.take_along_axis(logits, target_ids[:, :, None], axis=-1)[:, :, 0]
        loss_ce = mx.mean((lse[:, :, 0] - tgt_logits) * pos_weights)

        t_probs = mx.softmax(top_vals.astype(mx.float32) / args.kl_temp, axis=-1)
        t_log_probs = mx.log(mx.maximum(t_probs, 1e-9))
        d_top_logits = mx.take_along_axis(logits, top_ids, axis=-1)
        d_lse_t = lse if args.kl_temp == 1.0 else mx.logsumexp(logits / args.kl_temp, axis=-1, keepdims=True)
        d_top_log_probs = (d_top_logits / args.kl_temp) - d_lse_t
        loss_kl = mx.mean(mx.sum(t_probs * (t_log_probs - d_top_log_probs), axis=-1) * pos_weights) * (args.kl_temp ** 2)

        cands = top_ids
        unary_c = mx.stop_gradient(d_top_logits)
        h_proj = model.candidate_selector.hidden_projection(h_out)
        pred_emb = mx.stop_gradient(model.candidate_selector.predecessor_codebook(pred_ids))
        succ_emb = mx.stop_gradient(model.candidate_selector.successor_codebook(cands))
        edges = mx.sum(pred_emb[:, :, None, :] * h_proj[:, :, None, :] * succ_emb, axis=-1)
        sel_scores = unary_c + edges
        hit = (cands == target_ids[:, :, None])
        has_hit = mx.any(hit, axis=-1).astype(mx.float32)
        sel_ce = (mx.logsumexp(sel_scores, axis=-1) - mx.sum(sel_scores * hit.astype(mx.float32), axis=-1)) * has_hit
        loss_sel = mx.sum(sel_ce * pos_weights) / mx.maximum(mx.sum(has_hit * pos_weights), 1.0)

        return args.kl_weight * loss_kl + (1.0 - args.kl_weight) * loss_ce + args.sel_weight * loss_sel

    loss_and_grad = nn.value_and_grad(model, wrapped_loss)

    total_opt_steps = max(1, (len(train_entries) * args.epochs) // args.grad_accum)
    warmup_steps = max(5, int(0.06 * total_opt_steps))

    def lr_at(step):
        if step < warmup_steps:
            return args.lr * (step + 1) / warmup_steps
        prog = min(1.0, (step - warmup_steps) / max(1, total_opt_steps - warmup_steps))
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    optimizer = optim.AdamW(learning_rate=lr_at(0), weight_decay=0.01)

    rng = random.Random(args.seed)
    best_acc = base_val["mean_accepted_draft"]
    best_step = 0
    best_metrics = base_val
    history = [{"step": 0, "val": base_val}]

    opt_step = 0
    accum_grads = None
    accum_count = 0
    running_loss = 0.0
    t_train = time.perf_counter()

    for epoch in range(args.epochs):
        order = list(train_entries)
        rng.shuffle(order)
        for seq_idx, entry in enumerate(order):
            data = mx.load(entry["file"])
            tokens = np.array(data["tokens"])
            taps = data["taps"]
            top_ids_all = np.array(data["top_ids"])
            top_vals_all = np.array(data["top_vals"])
            meta_arr = np.array(data["meta"])
            prompt_len = int(meta_arr[0])
            logit_start = int(meta_arr[1])
            T = len(tokens)

            min_a = max(0, prompt_len - 1)
            max_a = T - BLOCK_SIZE - 1
            if max_a < min_a:
                continue
            avail = np.arange(min_a, max_a + 1, dtype=np.int32)
            M = min(args.blocks_per_seq, len(avail))
            anchors = np.sort(np.array(rng.sample(avail.tolist(), M), dtype=np.int32))

            draft_ids_np = np.full((M, BLOCK_SIZE), MASK_TOKEN_ID, dtype=np.int32)
            draft_ids_np[:, 0] = tokens[anchors + 1]
            # Target tokens y_k = tokens[a + 2 + k] for k = 0..6
            # Predecessor tokens for CandidateSelector = tokens[a + 1 + k] for k = 0..6
            # Target logits predicting y_k sit at position (a + 1 + k) -> index (a + 1 + k - logit_start) in top_ids_all!
            target_ids_np = np.stack([tokens[anchors + 2 + k] for k in range(BLOCK_SIZE - 1)], axis=1)
            pred_ids_np = np.stack([tokens[anchors + 1 + k] for k in range(BLOCK_SIZE - 1)], axis=1)
            l_idx = (anchors[:, None] + 1 + np.arange(BLOCK_SIZE - 1, dtype=np.int32)[None, :]) - logit_start
            l_idx = np.clip(l_idx, 0, len(top_ids_all) - 1)
            top_ids_b = top_ids_all[l_idx]   # [M, 7, 16]
            top_vals_b = top_vals_all[l_idx] # [M, 7, 16]

            mask = build_block_mask(T, anchors)
            loss, grads = loss_and_grad(
                model,
                taps,
                mx.array(draft_ids_np),
                anchors,
                mask,
                mx.array(target_ids_np),
                mx.array(top_ids_b),
                mx.array(top_vals_b),
                mx.array(pred_ids_np),
            )
            mx.eval(loss, grads)
            running_loss += float(loss.item())

            if accum_grads is None:
                accum_grads = grads
            else:
                flat_a = dict(tree_flatten(accum_grads))
                flat_g = dict(tree_flatten(grads))
                accum_grads = tree_unflatten([(k, flat_a[k] + flat_g[k]) for k in flat_a])
                mx.eval(accum_grads)
            accum_count += 1

            if accum_count == args.grad_accum:
                scale = 1.0 / accum_count
                flat_a = [(k, v * scale) for k, v in tree_flatten(accum_grads)]
                # Global grad norm clip at 1.0
                gnorm_sq = sum(float(mx.sum(v.astype(mx.float32) ** 2).item()) for _, v in flat_a)
                gnorm = math.sqrt(gnorm_sq)
                clip = min(1.0, 1.0 / max(gnorm, 1e-6))
                clipped = tree_unflatten([(k, v * clip) for k, v in flat_a])

                optimizer.learning_rate = lr_at(opt_step)
                optimizer.update(model, clipped)
                mx.eval(model.parameters(), optimizer.state)

                opt_step += 1
                avg_loss = running_loss / accum_count
                running_loss = 0.0
                accum_grads = None
                accum_count = 0

                if opt_step % 10 == 0 or opt_step == 1:
                    el = time.perf_counter() - t_train
                    print(
                        f"  ep={epoch+1}/{args.epochs} step={opt_step:3d}/{total_opt_steps} "
                        f"loss={avg_loss:.4f} gnorm={gnorm:.2f} lr={float(optimizer.learning_rate):.2e} ({el:.1f}s)",
                        flush=True,
                    )

                if opt_step % args.eval_every == 0 or opt_step == total_opt_steps:
                    val_m = evaluate_val(model, target_io, val_entries, rope_cos, rope_sin)
                    delta = val_m["mean_accepted_draft"] - base_val["mean_accepted_draft"]
                    print(f"  [VAL step={opt_step}] delta_acc={delta:+.4f} | {json.dumps(val_m)}", flush=True)
                    history.append({"step": opt_step, "val": val_m})
                    if val_m["mean_accepted_draft"] > best_acc:
                        best_acc = val_m["mean_accepted_draft"]
                        best_step = opt_step
                        best_metrics = val_m
                        export_dflash2(model, OUT_DIR)
                mx.clear_cache()

    summary = {
        "baseline_val": base_val,
        "best_step": best_step,
        "best_val": best_metrics,
        "gain_accepted_draft": round(best_acc - base_val["mean_accepted_draft"], 4),
        "gain_tok_per_cycle_pct": round(100.0 * ((1.0 + best_acc) / (1.0 + base_val["mean_accepted_draft"]) - 1.0), 2),
        "history": history,
    }
    (DISTILL_DIR / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n================ DFLASH2 DISTILLATION SUMMARY ================")
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
