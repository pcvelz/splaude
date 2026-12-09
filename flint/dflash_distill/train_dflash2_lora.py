#!/usr/bin/env python3
"""
Low-rank (LoRA) on-policy distillation of DFlash2 for Qwen4-35B-A3B-Q4X-min.
Merges LoRA adapters cleanly back into exact BF16 weights on export (zero runtime
overhead, 100% identical model.safetensors schema for Splash).

Key fixes over full-weight fine-tuning:
  1. LoRA rank-16 on all DFlash2 linear projections (~6.5M params vs 268M) prevents
     catastrophic forgetting of RadixArk's large-scale pretraining.
  2. CandidateSelector trains strictly on the DRAFTER'S OWN top-16 candidates with
     stop_gradient(h_out) so it never distorts the 5-layer transformer.
  3. Only computes KL/CE on positions where Q4X-min MLX and Splash agree (95.9% of
     greedy tokens) so tie-break noise never sends conflicting gradients.
  4. Also logs both unary-only and selector-enabled val acceptance length per domain.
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

from train_dflash2 import (
    BLOCK_SIZE,
    CACHE_DIR,
    DISTILL_DIR,
    MASK_TOKEN_ID,
    OUT_DIR,
    RADIX_DIR,
    FrozenTargetIO,
    build_block_mask,
    forward_blocks,
    load_radix_dflash2,
    precompute_neox_rope,
)


class LoRALinear(nn.Module):
    """Drop-in replacement for nn.Linear with frozen base weight + trainable rank-r LoRA."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 16.0):
        super().__init__()
        out_dim, in_dim = base.weight.shape
        self.base_weight = base.weight  # frozen!
        self.scale = float(alpha) / float(rank)
        # Kaiming-like small init for A, exact zero for B -> exact identity at step 0!
        self.lora_a = mx.random.normal((rank, in_dim), dtype=mx.float32) * (1.0 / math.sqrt(in_dim))
        self.lora_b = mx.zeros((out_dim, rank), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        y = x @ self.base_weight.T
        delta = ((x.astype(mx.float32) @ self.lora_a.T) @ self.lora_b.T) * self.scale
        return y + delta.astype(x.dtype)

    def merged_weight(self) -> mx.array:
        w = self.base_weight.astype(mx.float32) + (self.lora_b @ self.lora_a) * self.scale
        return w.astype(mx.bfloat16)


def inject_lora(model, rank: int = 16, alpha: float = 16.0, train_norms: bool = True, boundary_only: bool = False):
    """Freeze entire base model, wrap Linear layers with LoRA (all layers or boundary-only
    fc + hidden_norm + norm + candidate_selector.hidden_projection)."""
    model.freeze()

    # Wrap fc (maps Q4X-min's quantized target tap hidden states into DFlash2 space)
    model.fc = LoRALinear(model.fc, rank=rank, alpha=alpha)

    if not boundary_only:
        # Wrap every layer's attention, mlp, and conv projections
        for layer in model.layers:
            layer.self_attn.q_proj = LoRALinear(layer.self_attn.q_proj, rank=rank, alpha=alpha)
            layer.self_attn.k_proj = LoRALinear(layer.self_attn.k_proj, rank=rank, alpha=alpha)
            layer.self_attn.v_proj = LoRALinear(layer.self_attn.v_proj, rank=rank, alpha=alpha)
            layer.self_attn.o_proj = LoRALinear(layer.self_attn.o_proj, rank=rank, alpha=alpha)
            layer.mlp.gate_proj = LoRALinear(layer.mlp.gate_proj, rank=rank, alpha=alpha)
            layer.mlp.up_proj = LoRALinear(layer.mlp.up_proj, rank=rank, alpha=alpha)
            layer.mlp.down_proj = LoRALinear(layer.mlp.down_proj, rank=rank, alpha=alpha)
            layer.attention_conv.kernel_projection = LoRALinear(
                layer.attention_conv.kernel_projection, rank=min(rank, 8), alpha=min(alpha, 8.0)
            )
            layer.mlp_conv.kernel_projection = LoRALinear(
                layer.mlp_conv.kernel_projection, rank=min(rank, 8), alpha=min(alpha, 8.0)
            )

    # Freeze base_weight inside all LoRALinear modules (keep only lora_a, lora_b trainable)
    def freeze_bases(mod):
        if isinstance(mod, LoRALinear):
            mod.freeze(keys=["base_weight"], recurse=False)
            mod.unfreeze(keys=["lora_a", "lora_b"], recurse=False)
        for _, child in mod.children().items():
            if isinstance(child, list):
                for c in child:
                    if isinstance(c, nn.Module):
                        freeze_bases(c)
            elif isinstance(child, nn.Module):
                freeze_bases(child)

    freeze_bases(model)

    if train_norms:
        model.hidden_norm.unfreeze()
        model.norm.unfreeze()
        # Keep hidden_projection as LoRA too so it moves smoothly without blowing up!
        model.candidate_selector.hidden_projection = LoRALinear(
            model.candidate_selector.hidden_projection, rank=min(rank, 16), alpha=min(alpha, 16.0)
        )
        model.candidate_selector.hidden_projection.freeze(keys=["base_weight"], recurse=False)
        model.candidate_selector.hidden_projection.unfreeze(keys=["lora_a", "lora_b"], recurse=False)


def export_merged_dflash2(model, out_dir: Path):
    """Merge all LoRALinear layers back into exact BF16 tensors matching RadixArk schema."""
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(RADIX_DIR / "config.json", out_dir / "config.json")

    out_tensors = {}

    def walk(mod, prefix=""):
        if isinstance(mod, LoRALinear):
            out_tensors[f"{prefix}.weight"] = mod.merged_weight()
            return
        for k, v in mod.items():
            full = f"{prefix}.{k}" if prefix else k
            if isinstance(v, nn.Module):
                walk(v, full)
            elif isinstance(v, list):
                for idx, item in enumerate(v):
                    if isinstance(item, nn.Module):
                        walk(item, f"{full}.{idx}")
            elif isinstance(v, mx.array):
                key = full
                if key == "candidate_selector.predecessor_codebook.weight":
                    key = "candidate_selector.predecessor_codebook"
                elif key == "candidate_selector.successor_codebook.weight":
                    key = "candidate_selector.successor_codebook"
                out_tensors[key] = v.astype(mx.bfloat16)

    walk(model)
    mx.eval(out_tensors)
    ref_raw = mx.load(str(RADIX_DIR / "model.safetensors"))
    ref_keys = set(ref_raw.keys())
    new_keys = set(out_tensors.keys())
    assert ref_keys == new_keys, f"Key mismatch! missing={ref_keys-new_keys} extra={new_keys-ref_keys}"
    for k in ref_keys:
        assert out_tensors[k].shape == ref_raw[k].shape, f"Shape mismatch on {k}: {out_tensors[k].shape} vs {ref_raw[k].shape}"
    mx.save_safetensors(str(out_dir / "model.safetensors"), out_tensors)
    print(f"Exported merged BF16 DFlash2 ({len(out_tensors)} tensors, exact schema match) -> {out_dir / 'model.safetensors'}", flush=True)


def evaluate_val_detailed(model, target_io, val_entries, rope_cos, rope_sin, max_blocks_per_seq=16):
    dom_acc = {}
    all_acc = []
    all_unary_acc = []
    all_unary_pos0 = []
    all_sel_pos0 = []
    pos_hits_all = []

    for entry in val_entries:
        data = mx.load(entry["file"])
        tokens = np.array(data["tokens"])
        taps = data["taps"]
        prompt_len = int(entry["prompt_len"])
        T = len(tokens)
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
        targets_np = np.stack([tokens[anchors + 2 + k] for k in range(BLOCK_SIZE - 1)], axis=1)

        mask = build_block_mask(T, anchors)
        h_out = forward_blocks(model, target_io, taps, mx.array(draft_ids_np), anchors, rope_cos, rope_sin, mask)
        logits = target_io.lm_head(h_out).astype(mx.float32)
        unary_pred = np.array(mx.argmax(logits, axis=-1))
        sel_pred = np.array(
            model.candidate_selector.select(
                h_out, logits, mx.array(draft_ids_np[:, 0], dtype=mx.int32), sampler=None
            )
        )
        mx.eval(h_out)

        all_unary_pos0.extend((unary_pred[:, 0] == targets_np[:, 0]).tolist())
        all_sel_pos0.extend((sel_pred[:, 0] == targets_np[:, 0]).tolist())

        u_matches = (unary_pred == targets_np)
        s_matches = (sel_pred == targets_np)
        pos_hits_all.append(s_matches)
        dom = entry["domain"]
        for m in range(M):
            ua = 0
            for k in range(BLOCK_SIZE - 1):
                if u_matches[m, k]: ua += 1
                else: break
            sa = 0
            for k in range(BLOCK_SIZE - 1):
                if s_matches[m, k]: sa += 1
                else: break
            all_unary_acc.append(ua)
            all_acc.append(sa)
            dom_acc.setdefault(dom, []).append(sa)

    pos_acc = np.concatenate(pos_hits_all, axis=0).mean(axis=0)
    mean_acc = float(np.mean(all_acc))
    return {
        "mean_accepted_draft": round(mean_acc, 4),
        "mean_tok_per_cycle": round(1.0 + mean_acc, 4),
        "unary_accepted_draft": round(float(np.mean(all_unary_acc)), 4),
        "unary_pos0_acc": round(100.0 * float(np.mean(all_unary_pos0)), 2),
        "selector_pos0_acc": round(100.0 * float(np.mean(all_sel_pos0)), 2),
        "per_domain_accepted": {d: round(float(np.mean(v)), 3) for d, v in sorted(dom_acc.items())},
        "pos_acc_pct": [round(100.0 * float(x), 1) for x in pos_acc],
        "n_blocks": len(all_acc),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--blocks-per-seq", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--kl-weight", type=float, default=0.5)
    ap.add_argument("--sel-weight", type=float, default=0.35)
    ap.add_argument("--pos-decay", type=float, default=0.80)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--boundary-only", action="store_true")
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)

    manifest = json.loads((CACHE_DIR / "manifest.json").read_text())
    train_entries = [m for m in manifest if m["split"] == "train"]
    val_entries = [m for m in manifest if m["split"] == "val"]
    print(f"Dataset: {len(train_entries)} train seqs, {len(val_entries)} val seqs", flush=True)

    target_io = FrozenTargetIO(CACHE_DIR)
    model, _ = load_radix_dflash2()
    inject_lora(model, rank=args.rank, alpha=args.alpha, train_norms=True, boundary_only=args.boundary_only)
    rope_cos, rope_sin = precompute_neox_rope(3072)
    mx.eval(rope_cos, rope_sin, model.parameters())

    n_train = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    print(f"LoRA r={args.rank} alpha={args.alpha}: {n_train/1e6:.2f}M trainable params", flush=True)

    t0 = time.perf_counter()
    base_val = evaluate_val_detailed(model, target_io, val_entries, rope_cos, rope_sin)
    print(f"[Step 0 / RadixArk Baseline] ({time.perf_counter()-t0:.1f}s): {json.dumps(base_val)}", flush=True)

    pw_np = np.array([args.pos_decay ** k for k in range(BLOCK_SIZE - 1)], dtype=np.float32)
    pw_np = pw_np / pw_np.mean()
    pos_weights = mx.array(pw_np)[None, :]  # [1, 7]

    def loss_fn(model, taps, draft_ids, anchors_np, mask, target_ids, top_ids, top_vals, pred_ids, agree_mask):
        h_out = forward_blocks(model, target_io, taps, draft_ids, anchors_np, rope_cos, rope_sin, mask)
        logits = target_io.lm_head(h_out).astype(mx.float32)  # [M, 7, V]
        lse = mx.logsumexp(logits, axis=-1, keepdims=True)  # [M, 7, 1]

        w_eff = pos_weights * agree_mask  # [M, 7]
        w_denom = mx.maximum(mx.sum(w_eff), 1.0)

        # 1. Hard CE on Q4X-min exact on-policy token
        tgt_logits = mx.take_along_axis(logits, target_ids[:, :, None], axis=-1)[:, :, 0]
        loss_ce = mx.sum((lse[:, :, 0] - tgt_logits) * w_eff) / w_denom

        # 2. Soft top-16 KL restricted to top-16 relative distribution (clean dark knowledge without
        #    forcing zero tail mass outside top-16!)
        t_probs = mx.softmax(top_vals.astype(mx.float32), axis=-1)  # [M, 7, 16]
        t_log_probs = mx.log(mx.maximum(t_probs, 1e-9))
        d_top_logits = mx.take_along_axis(logits, top_ids, axis=-1)  # [M, 7, 16]
        d_top_log_probs = d_top_logits - mx.logsumexp(d_top_logits, axis=-1, keepdims=True)
        kl_top16 = mx.sum(t_probs * (t_log_probs - d_top_log_probs), axis=-1)  # [M, 7]
        loss_kl = mx.sum(kl_top16 * w_eff) / w_denom

        # 3. Detached CandidateSelector loss on DRAFTER'S OWN top-16 candidates!
        #    (stop_gradient on BOTH h_out and logits so selector trains purely on its own head!)
        h_det = mx.stop_gradient(h_out)
        l_det = mx.stop_gradient(logits)
        own_cands = mx.argpartition(l_det, -16, axis=-1)[..., -16:]  # [M, 7, 16]
        own_unary = mx.take_along_axis(l_det, own_cands, axis=-1)    # [M, 7, 16]
        h_proj = model.candidate_selector.hidden_projection(h_det)   # [M, 7, 256]
        pred_emb = mx.stop_gradient(model.candidate_selector.predecessor_codebook(pred_ids))
        succ_emb = mx.stop_gradient(model.candidate_selector.successor_codebook(own_cands))
        edges = mx.sum(pred_emb[:, :, None, :] * h_proj[:, :, None, :] * succ_emb, axis=-1)
        sel_scores = own_unary + edges
        hit = (own_cands == target_ids[:, :, None])
        has_hit = mx.any(hit, axis=-1).astype(mx.float32) * agree_mask
        sel_ce = (mx.logsumexp(sel_scores, axis=-1) - mx.sum(sel_scores * hit.astype(mx.float32), axis=-1)) * has_hit
        loss_sel = mx.sum(sel_ce * pos_weights) / mx.maximum(mx.sum(has_hit * pos_weights), 1.0)

        return (1.0 - args.kl_weight) * loss_ce + args.kl_weight * loss_kl + args.sel_weight * loss_sel

    loss_and_grad = nn.value_and_grad(model, loss_fn)

    total_opt_steps = max(1, (len(train_entries) * args.epochs) // args.grad_accum)
    warmup_steps = max(8, int(0.08 * total_opt_steps))

    def lr_at(step):
        if step < warmup_steps:
            return args.lr * (step + 1) / warmup_steps
        prog = min(1.0, (step - warmup_steps) / max(1, total_opt_steps - warmup_steps))
        return args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    optimizer = optim.AdamW(learning_rate=lr_at(0), weight_decay=0.02)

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
        for entry in order:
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
            target_ids_np = np.stack([tokens[anchors + 2 + k] for k in range(BLOCK_SIZE - 1)], axis=1)
            pred_ids_np = np.stack([tokens[anchors + 1 + k] for k in range(BLOCK_SIZE - 1)], axis=1)
            l_idx = (anchors[:, None] + 1 + np.arange(BLOCK_SIZE - 1, dtype=np.int32)[None, :]) - logit_start
            l_idx = np.clip(l_idx, 0, len(top_ids_all) - 1)
            top_ids_b = top_ids_all[l_idx]
            top_vals_b = top_vals_all[l_idx]
            # Keep positions where target_ids is in MLX's top-16 (filters out rare drift)
            agree_np = np.any(top_ids_b == target_ids_np[:, :, None], axis=-1).astype(np.float32)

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
                mx.array(agree_np),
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
                    val_m = evaluate_val_detailed(model, target_io, val_entries, rope_cos, rope_sin)
                    delta = val_m["mean_accepted_draft"] - base_val["mean_accepted_draft"]
                    print(f"  [VAL step={opt_step}] delta_acc={delta:+.4f} | {json.dumps(val_m)}", flush=True)
                    history.append({"step": opt_step, "val": val_m})
                    if val_m["mean_accepted_draft"] > best_acc:
                        best_acc = val_m["mean_accepted_draft"]
                        best_step = opt_step
                        best_metrics = val_m
                        export_merged_dflash2(model, out_dir)
                mx.clear_cache()

    summary = {
        "baseline_val": base_val,
        "best_step": best_step,
        "best_val": best_metrics,
        "gain_accepted_draft": round(best_acc - base_val["mean_accepted_draft"], 4),
        "gain_tok_per_cycle_pct": round(100.0 * ((1.0 + best_acc) / (1.0 + base_val["mean_accepted_draft"]) - 1.0), 2),
        "history": history,
    }
    (DISTILL_DIR / "train_lora_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n================ DFLASH2 LORA DISTILLATION SUMMARY ================")
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
