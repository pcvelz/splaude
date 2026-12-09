# On-Policy DFlash2 Distillation Pipeline (MLX)

This directory contains a complete, zero-leakage on-policy DFlash2 drafter distillation pipeline for `Qwen4-35B-A3B` in MLX:

1. **`collect_onpolicy.py`** — Collects on-policy target trajectories from a running Flint / Splash OpenAI-compatible server.
2. **`extract_hidden.py`** — Extracts BF16 target hidden-state taps (layers `[20, 24, 28, 32, 36]` `attn_hyper_connection` `mixed` outputs) + top-16 target logits in MLX.
3. **`train_dflash2.py`** — Full-weight DFlash2 KL distillation trainer in MLX.
4. **`train_dflash2_lora.py`** — Parameter-efficient LoRA / boundary / `CandidateSelector` distillation trainer in MLX.

> **Note:** On general-domain code/prose, `latentmode/Qwen4-35B-A3B-Q4X-min` already achieves `95.9%` BF16 greedy token alignment, so unmodified `RadixArk/Qwen4-35B-A3B-Dflash2` remains the recommended general default. This pipeline is intended for fine-tuning a domain-specialized DFlash2 drafter on a specific codebase or narrow domain corpus.
