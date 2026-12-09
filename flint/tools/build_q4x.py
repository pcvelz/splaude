#!/usr/bin/env python3
"""
Standalone co-designed Qwen4-35B-A3B checkpoint builder for Splash / Apple Silicon.
Builds three modular hardlink-sharing checkpoints from official BF16 + cached imatrix:
  - Q4X-min  (ship target): 4-bit refined experts, 4/5-bit refined trunk, bf16 routers, 8-bit indexer/gates
  - Q4X-lean (fallback):    4-bit refined experts, 5/6-bit refined trunk, bf16 routers, 8-bit indexer/gates
  - Q3X-min  (max-speed):   oQ3e's 3-bit experts + Q4X-min's 4/5-bit trunk

All static tensors (12.2 GB PLE shards, BF16 vision, mtp.*, norms, conv1d, A_log, dt_bias,
mlp.gate, embed_tokens, in_proj_a/b, index_qk_proj, shared_expert_gate, block_inject_weight)
are copied byte-for-byte from oQ3e-mtp-coherent and hardlinked across all three checkpoints.
"""
import gc
import json
import math
import os
import shutil
import struct
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import numpy as np
import psutil

BF16_DIR = Path(os.environ.get("FLINT_BF16_DIR", "./Qwen4-35B-A3B-BF16"))
IMATRIX_PATH = Path(os.environ.get("FLINT_IMATRIX_PATH", "./qwen4-35b-imatrix.npz"))
OQ3E_DIR = Path(os.environ.get("FLINT_STATIC_SRC_DIR", "./Qwen4-35B-A3B-oQ3e-mtp-coherent"))
BASE_OUT = Path(os.environ.get("FLINT_OUT_DIR", "./models"))
SHARED_DIR = BASE_OUT / "_shared_shards"

ALPHAS = (1.0, 0.95, 0.90, 0.85, 0.80)
LIMIT_BYTES = 30 << 30
MIN_FREE_BYTES = 5 << 30


def start_watchdog():
    def _watch():
        peak = 0
        min_free = 1 << 60
        while True:
            used = mx.get_active_memory() + mx.get_cache_memory()
            free = psutil.virtual_memory().available
            peak = max(peak, used)
            min_free = min(min_free, free)
            if used > LIMIT_BYTES or free < MIN_FREE_BYTES:
                print(
                    f"WATCHDOG ABORT: mlx={used/1e9:.2f}GB free={free/1e9:.2f}GB",
                    file=sys.stderr,
                    flush=True,
                )
                os._exit(42)
            time.sleep(1.0)
    t = threading.Thread(target=_watch, daemon=True)
    t.start()


class LazySafetensorsReader:
    """Memory-safe single-tensor loader from sharded safetensors (zero full-shard RAM bloat)."""
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self.weight_map = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        self._headers = {}

    def _get_header(self, shard_name: str):
        if shard_name not in self._headers:
            p = self.model_dir / shard_name
            with open(p, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen))
            self._headers[shard_name] = (8 + hlen, hdr)
        return self._headers[shard_name]

    def load_tensor(self, key: str) -> mx.array:
        shard_name = self.weight_map[key]
        base_off, hdr = self._get_header(shard_name)
        info = hdr[key]
        dtype_str = info["dtype"]
        shape = tuple(info["shape"])
        s, e = info["data_offsets"]
        nbytes = e - s
        with open(self.model_dir / shard_name, "rb") as f:
            f.seek(base_off + s)
            raw = f.read(nbytes)
        if dtype_str == "BF16":
            arr = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
            return mx.array(arr).view(mx.bfloat16)
        elif dtype_str == "F32":
            arr = np.frombuffer(raw, dtype=np.float32).reshape(shape)
            return mx.array(arr)
        elif dtype_str == "F16":
            arr = np.frombuffer(raw, dtype=np.float16).reshape(shape)
            return mx.array(arr)
        elif dtype_str == "U32":
            arr = np.frombuffer(raw, dtype=np.uint32).reshape(shape)
            return mx.array(arr)
        elif dtype_str == "I64":
            arr = np.frombuffer(raw, dtype=np.int64).reshape(shape)
            return mx.array(arr)
        elif dtype_str == "U8":
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
            return mx.array(arr)
        else:
            raise ValueError(f"Unsupported dtype {dtype_str} for {key}")


def quantize_imatrix_clip(
    w_bf16: mx.array,
    bits: int,
    group_size: int = 64,
    imatrix_diag: mx.array | None = None,
    alphas=ALPHAS,
):
    """
    Per-group imatrix-weighted clip search using MLX's native affine quantizer.
    Works on 2D [M, K] or 3D [E, M, K] tensors.
    Returns (wq_u32, scales_bf16, biases_bf16, rel_err_float).
    """
    w = w_bf16.astype(mx.float32)
    orig_shape = w.shape
    K = orig_shape[-1]
    assert K % group_size == 0, f"K={K} not divisible by gs={group_size}"
    G = K // group_size
    wg = w.reshape(*orig_shape[:-1], G, group_size)

    if imatrix_diag is not None:
        # shape [K] or [E, K]
        if imatrix_diag.ndim == 1:
            d = mx.maximum(imatrix_diag.astype(mx.float32), 1e-8).reshape(1, G, group_size)
        else:
            # [E, K] -> [E, 1, G, group_size]
            d = mx.maximum(imatrix_diag.astype(mx.float32), 1e-8).reshape(orig_shape[0], 1, G, group_size)
    else:
        d = mx.ones((1, G, group_size), dtype=mx.float32)

    w_min = mx.min(wg, axis=-1, keepdims=True)
    w_max = mx.max(wg, axis=-1, keepdims=True)
    mid = 0.5 * (w_min + w_max)
    half = 0.5 * (w_max - w_min)

    best_err = None
    best_alpha = mx.ones(w_min.shape, dtype=mx.float32)

    for a in alphas:
        if a == 1.0:
            wc = w
        else:
            lo = mid - half * a
            hi = mid + half * a
            wc = mx.clip(wg, lo, hi).reshape(orig_shape)
        wq, sc, bi = mx.quantize(wc, group_size=group_size, bits=bits)
        wh = mx.dequantize(wq, sc, bi, group_size=group_size, bits=bits).astype(mx.float32)
        diff = (w - wh).reshape(*orig_shape[:-1], G, group_size)
        err = mx.sum(d * diff * diff, axis=-1, keepdims=True)
        if best_err is None:
            best_err = err
        else:
            better = err < best_err
            best_err = mx.where(better, err, best_err)
            best_alpha = mx.where(better, a, best_alpha)
        mx.eval(best_err, best_alpha)

    lo_best = mid - half * best_alpha
    hi_best = mid + half * best_alpha
    w_best = mx.clip(wg, lo_best, hi_best).reshape(orig_shape)
    wq, sc, bi = mx.quantize(w_best, group_size=group_size, bits=bits)
    sc = sc.astype(mx.bfloat16)
    bi = bi.astype(mx.bfloat16)

    # Measure final imatrix-weighted relative error (with bf16 scales/biases!)
    wh_final = mx.dequantize(wq, sc, bi, group_size=group_size, bits=bits).astype(mx.float32)
    diff_f = (w - wh_final).reshape(*orig_shape[:-1], G, group_size)
    num = float(mx.sum(d * diff_f * diff_f).item())
    den = float(mx.sum(d * wg * wg).item()) + 1e-12
    rel_err = math.sqrt(num / den)
    mx.eval(wq, sc, bi)
    return wq, sc, bi, rel_err


def classify_trunk_module(mlx_mod_name: str):
    """Return (tensor_class, bf16_weight_key) if this module is a re-quantized trunk linear, else None."""
    if mlx_mod_name == "language_model.lm_head":
        return ("lm_head", "lm_head.weight")
    if mlx_mod_name.startswith("language_model.model.hyper_connection_mixer.input_mix_weight_"):
        bf_k = mlx_mod_name.replace("language_model.model.", "model.language_model.", 1) + ".weight"
        return ("hc_mix", bf_k)
    if not mlx_mod_name.startswith("language_model.model.layers."):
        return None
    parts = mlx_mod_name.split(".")
    tail = ".".join(parts[4:])
    bf_k = mlx_mod_name.replace("language_model.model.", "model.language_model.", 1) + ".weight"
    if tail in ("attn_hyper_connection.input_mix_weight_down", "attn_hyper_connection.input_mix_weight_up",
                "mlp_hyper_connection.input_mix_weight_down", "mlp_hyper_connection.input_mix_weight_up"):
        return ("hc_mix", bf_k)
    if tail in ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"):
        return ("gdn_proj", bf_k)
    if tail in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"):
        return ("qsa_proj", bf_k)
    if tail in ("mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj"):
        return ("shared_expert", bf_k)
    if tail in ("ple.key_proj", "ple.value_proj"):
        return ("ple_kv", bf_k)
    return None


def main():
    start_watchdog()
    t_start = time.perf_counter()
    SHARED_DIR.mkdir(parents=True, exist_ok=True)

    bf_reader = LazySafetensorsReader(BF16_DIR)
    oq_reader = LazySafetensorsReader(OQ3E_DIR)
    oq_cfg = json.loads((OQ3E_DIR / "config.json").read_text())
    oq_quant = oq_cfg["quantization"]

    print("Loading imatrix cache...", flush=True)
    im_npz = np.load(IMATRIX_PATH)
    im_keys = set(im_npz.files)

    def get_im(mlx_mod_name: str):
        k = f"{mlx_mod_name}.in_sum2"
        if k in im_keys:
            return mx.array(im_npz[k])
        return None

    # Categorize every tensor in oQ3e into:
    #   1) static (copied byte-for-byte from oQ3e: PLE shards, vision, mtp, norms, routers, embed, in_proj_a/b, index_qk, etc.)
    #   2) experts3 (oQ3e's 3-bit routed switch_mlp tensors)
    #   3) trunk_modules (the modules we re-quantize from BF16 into min & lean trunks)
    all_oq_keys = sorted(oq_reader.weight_map.keys())
    trunk_modules = {}  # mlx_mod_name -> (tclass, bf16_key)
    static_keys = []
    experts3_keys = []

    for k in all_oq_keys:
        if ".mlp.switch_mlp." in k and k.startswith("language_model.model.layers."):
            experts3_keys.append(k)
            continue
        # Check if parent module is a re-quantized trunk module
        if k.endswith((".weight", ".scales", ".biases")):
            mod = k.rsplit(".", 1)[0]
            cl = classify_trunk_module(mod)
            if cl is not None:
                trunk_modules[mod] = cl
                continue
        static_keys.append(k)

    print(
        f"Categorized: {len(static_keys)} static tensors | {len(experts3_keys)} expert3 tensors | {len(trunk_modules)} trunk modules",
        flush=True,
    )

    # ===== STEP 1: Save shared static shards (skip if already built) =====
    static_meta_path = SHARED_DIR / "static_manifest.json"
    if not static_meta_path.exists():
        print("\n[Step 1/4] Extracting shared static shards (PLE + Vision + MTP + norms + routers + embed)...", flush=True)
        static_map = {}
        cur_tensors = {}
        cur_bytes = 0
        shard_idx = 1
        MAX_SHARD = 4_200_000_000
        for i, k in enumerate(static_keys):
            arr = oq_reader.load_tensor(k)
            nbytes = arr.nbytes
            if cur_tensors and cur_bytes + nbytes > MAX_SHARD:
                sname = f"static-{shard_idx:05d}.safetensors"
                mx.save_safetensors(str(SHARED_DIR / sname), cur_tensors)
                for tk in cur_tensors:
                    static_map[tk] = sname
                print(f"  Wrote {sname} ({len(cur_tensors)} tensors, {cur_bytes/1e9:.2f} GB)", flush=True)
                cur_tensors = {}
                cur_bytes = 0
                shard_idx += 1
                mx.clear_cache()
            cur_tensors[k] = arr
            cur_bytes += nbytes
        if cur_tensors:
            sname = f"static-{shard_idx:05d}.safetensors"
            mx.save_safetensors(str(SHARED_DIR / sname), cur_tensors)
            for tk in cur_tensors:
                static_map[tk] = sname
            print(f"  Wrote {sname} ({len(cur_tensors)} tensors, {cur_bytes/1e9:.2f} GB)", flush=True)
            cur_tensors = {}
            mx.clear_cache()
        static_meta_path.write_text(json.dumps(static_map, indent=2))
    else:
        static_map = json.loads(static_meta_path.read_text())
        print(f"[Step 1/4] Reusing existing static shards ({len(static_map)} tensors)", flush=True)

    # ===== STEP 2: Extract oQ3e 3-bit expert shards for Q3X-min =====
    exp3_meta_path = SHARED_DIR / "exp3_manifest.json"
    if not exp3_meta_path.exists():
        print("\n[Step 2/4] Extracting 3-bit expert shards for Q3X-min...", flush=True)
        exp3_map = {}
        for chunk_i, layer_start in enumerate(range(0, 40, 14), start=1):
            layer_end = min(layer_start + 14, 40)
            shard_t = {}
            for k in experts3_keys:
                lid = int(k.split(".layers.")[1].split(".")[0])
                if layer_start <= lid < layer_end:
                    shard_t[k] = oq_reader.load_tensor(k)
            sname = f"experts3-{chunk_i:05d}.safetensors"
            mx.save_safetensors(str(SHARED_DIR / sname), shard_t)
            for tk in shard_t:
                exp3_map[tk] = sname
            print(f"  Wrote {sname} (layers {layer_start}..{layer_end-1}, {sum(a.nbytes for a in shard_t.values())/1e9:.2f} GB)", flush=True)
            del shard_t
            mx.clear_cache()
        exp3_meta_path.write_text(json.dumps(exp3_map, indent=2))
    else:
        exp3_map = json.loads(exp3_meta_path.read_text())
        print(f"[Step 2/4] Reusing existing 3-bit expert shards ({len(exp3_map)} tensors)", flush=True)

    # ===== STEP 3: Build 4-bit imatrix-refined routed experts (all 40 layers) =====
    exp4_meta_path = SHARED_DIR / "exp4_manifest.json"
    exp4_errs_path = SHARED_DIR / "exp4_errors.json"
    if not exp4_meta_path.exists():
        print("\n[Step 3/4] Quantizing 40 layers x 256 routed experts to 4-bit g64 (imatrix clip search)...", flush=True)
        exp4_map = {}
        exp4_errs = {}
        # Process 10 layers per shard (4 shards of ~4.5 GB each)
        for chunk_i, layer_start in enumerate(range(0, 40, 10), start=1):
            layer_end = min(layer_start + 10, 40)
            shard_t = {}
            t_c = time.perf_counter()
            for lid in range(layer_start, layer_end):
                tl = time.perf_counter()
                gu = bf_reader.load_tensor(f"model.language_model.layers.{lid}.mlp.experts.gate_up_proj")
                dn = bf_reader.load_tensor(f"model.language_model.layers.{lid}.mlp.experts.down_proj")
                gate_w = gu[:, :512, :]
                up_w = gu[:, 512:, :]
                del gu

                layer_err = {}
                for pname, w3d in (("gate_proj", gate_w), ("up_proj", up_w), ("down_proj", dn)):
                    mlx_mod = f"language_model.model.layers.{lid}.mlp.switch_mlp.{pname}"
                    im_d = get_im(mlx_mod)
                    # Chunk along expert dim (32 experts at a time -> tiny peak GPU RAM!)
                    wqs, scs, bis = [], [], []
                    sq_errs = []
                    for e0 in range(0, 256, 32):
                        e1 = e0 + 32
                        im_sub = None if im_d is None else im_d[e0:e1]
                        wq, sc, bi, re = quantize_imatrix_clip(w3d[e0:e1], bits=4, group_size=64, imatrix_diag=im_sub)
                        wqs.append(wq); scs.append(sc); bis.append(bi)
                        sq_errs.append(re * re)
                    shard_t[f"{mlx_mod}.weight"] = mx.concatenate(wqs, axis=0)
                    shard_t[f"{mlx_mod}.scales"] = mx.concatenate(scs, axis=0)
                    shard_t[f"{mlx_mod}.biases"] = mx.concatenate(bis, axis=0)
                    mx.eval(shard_t[f"{mlx_mod}.weight"], shard_t[f"{mlx_mod}.scales"], shard_t[f"{mlx_mod}.biases"])
                    layer_err[pname] = round(math.sqrt(sum(sq_errs) / len(sq_errs)), 5)
                    del wqs, scs, bis
                del gate_w, up_w, dn
                mx.clear_cache()
                exp4_errs[f"layer_{lid}"] = layer_err
                print(
                    f"  Layer {lid:02d} 4-bit experts done in {time.perf_counter()-tl:.1f}s "
                    f"(rel_err g={layer_err['gate_proj']:.4f} u={layer_err['up_proj']:.4f} d={layer_err['down_proj']:.4f}) "
                    f"mlx={mx.get_active_memory()/1e9:.2f}GB",
                    flush=True,
                )
            sname = f"experts4-{chunk_i:05d}.safetensors"
            mx.save_safetensors(str(SHARED_DIR / sname), shard_t)
            for tk in shard_t:
                exp4_map[tk] = sname
            print(f"  Wrote {sname} ({sum(a.nbytes for a in shard_t.values())/1e9:.2f} GB) in {time.perf_counter()-t_c:.1f}s", flush=True)
            del shard_t
            mx.clear_cache()
            gc.collect()
        exp4_meta_path.write_text(json.dumps(exp4_map, indent=2))
        exp4_errs_path.write_text(json.dumps(exp4_errs, indent=2))
    else:
        exp4_map = json.loads(exp4_meta_path.read_text())
        exp4_errs = json.loads(exp4_errs_path.read_text())
        print(f"[Step 3/4] Reusing existing 4-bit expert shards ({len(exp4_map)} tensors)", flush=True)

    # ===== STEP 4: Build Trunk-min & Trunk-lean (with data-driven top-4 / top-6 sensitive layer +1 bit bump!) =====
    print("\n[Step 4/4] Quantizing trunk modules (min & lean) from BF16 + imatrix...", flush=True)
    # First score all 40 layers' attention/GDN projections at 4-bit to find the most sensitive layers!
    # Cache both 4-bit, 5-bit, and 6-bit outputs per trunk module? Even simpler:
    #   Each trunk module needs at most 2 bit widths (e.g. 4 & 5 for gdn/qsa; 5 & 6 for hc/shared/ple_kv/lm_head).
    #   Compute 4-bit first for all gdn_proj/qsa_proj to rank layer sensitivity!
    layer_4b_err = defaultdict(list)
    cached_q = {}  # (mod, bits) -> (wq, sc, bi, rel_err)

    # Quantize all gdn_proj & qsa_proj at 4-bit first to rank top sensitive layers
    for mod, (tclass, bf_k) in sorted(trunk_modules.items()):
        if tclass in ("gdn_proj", "qsa_proj"):
            w = bf_reader.load_tensor(bf_k)
            im_d = get_im(mod)
            wq, sc, bi, re = quantize_imatrix_clip(w, bits=4, group_size=64, imatrix_diag=im_d)
            cached_q[(mod, 4)] = (wq, sc, bi, re)
            lid = int(mod.split(".layers.")[1].split(".")[0])
            layer_4b_err[lid].append(re)
            del w

    ranked_layers = sorted(((sum(v)/len(v), lid) for lid, v in layer_4b_err.items()), reverse=True)
    top4_layers = {lid for _, lid in ranked_layers[:4]}
    top6_layers = {lid for _, lid in ranked_layers[:6]}
    print("Top 8 most sensitive trunk layers (by 4-bit imatrix rel_err):", [(l, round(e, 4)) for e, l in ranked_layers[:8]], flush=True)
    print(f"  Q4X-min  +1-bit protected layers (top 4): {sorted(top4_layers)}", flush=True)
    print(f"  Q4X-lean +1-bit protected layers (top 6): {sorted(top6_layers)}", flush=True)

    # Bit allocation tables per Claude R2 Section 2.5
    def bits_for(profile_name: str, mod: str, tclass: str) -> int:
        lid = int(mod.split(".layers.")[1].split(".")[0]) if ".layers." in mod else -1
        if profile_name == "min":
            bump = 1 if lid in top4_layers else 0
            base = {"lm_head": 5, "hc_mix": 5, "gdn_proj": 4, "qsa_proj": 4, "shared_expert": 5, "ple_kv": 5}[tclass]
            return min(6, base + bump) if tclass in ("gdn_proj", "qsa_proj", "hc_mix") else base
        else:  # lean
            bump = 1 if lid in top6_layers else 0
            base = {"lm_head": 6, "hc_mix": 6, "gdn_proj": 5, "qsa_proj": 5, "shared_expert": 6, "ple_kv": 6}[tclass]
            # Note: Splash has no 7-bit! Cap bumped 6-bit at 6 (or 8 for small layers? Keep 6 for lean HC, 6 for bumped 5->6)
            b = base + bump
            return 6 if b == 7 else b

    trunk_manifests = {}
    trunk_qconfigs = {}
    error_summary = {"experts_4bit_mean_rel_err": {}, "trunks": {}}
    for p in ("gate_proj", "up_proj", "down_proj"):
        vals = [exp4_errs[f"layer_{l}"][p] for l in range(40)]
        error_summary["experts_4bit_mean_rel_err"][p] = round(sum(vals)/len(vals), 5)

    for pname in ("min", "lean"):
        t_p = time.perf_counter()
        shard_t = {}
        qcfg_p = {}
        class_errs = defaultdict(list)
        for mod, (tclass, bf_k) in sorted(trunk_modules.items()):
            b = bits_for(pname, mod, tclass)
            if (mod, b) in cached_q:
                wq, sc, bi, re = cached_q[(mod, b)]
            else:
                w = bf_reader.load_tensor(bf_k)
                im_d = get_im(mod)
                wq, sc, bi, re = quantize_imatrix_clip(w, bits=b, group_size=64, imatrix_diag=im_d)
                # Cache 5-bit if lean will reuse it from min
                if pname == "min" and b == 5:
                    cached_q[(mod, 5)] = (wq, sc, bi, re)
                del w
            shard_t[f"{mod}.weight"] = wq
            shard_t[f"{mod}.scales"] = sc
            shard_t[f"{mod}.biases"] = bi
            qcfg_p[mod] = {"bits": b, "group_size": 64, "mode": "affine"}
            class_errs[f"{tclass}_{b}bit"].append(re)
        sname = f"trunk-{pname}.safetensors"
        mx.save_safetensors(str(SHARED_DIR / sname), shard_t)
        trunk_bytes = sum(a.nbytes for a in shard_t.values())
        print(f"  Wrote {sname} ({len(shard_t)} tensors, {trunk_bytes/1e9:.3f} GB) in {time.perf_counter()-t_p:.1f}s", flush=True)
        trunk_manifests[pname] = {tk: sname for tk in shard_t}
        trunk_qconfigs[pname] = qcfg_p
        error_summary["trunks"][pname] = {
            k: round(sum(v)/len(v), 5) for k, v in sorted(class_errs.items())
        }
        del shard_t
        mx.clear_cache()

    cached_q.clear()
    mx.clear_cache()

    # ===== Assemble the 3 checkpoint directories via hardlinks =====
    def assemble(name: str, exp_map: dict, exp_bits: int, trunk_name: str):
        dst = BASE_OUT / name
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True)
        # Copy non-weight files from oQ3e (tokenizer, LICENSE, generation_config, etc.)
        for item in OQ3E_DIR.iterdir():
            if item.name.startswith("._") or item.name in ("model.safetensors.index.json", "config.json", "README.md", "repro"):
                continue
            if item.suffix == ".safetensors":
                continue
            if item.is_file():
                shutil.copy2(item, dst / item.name)
            elif item.is_dir():
                shutil.copytree(item, dst / item.name, ignore=shutil.ignore_patterns("._*", ".DS_Store"))

        wmap = {}
        wmap.update(static_map)
        wmap.update(exp_map)
        wmap.update(trunk_manifests[trunk_name])
        for sname in sorted(set(wmap.values())):
            os.link(SHARED_DIR / sname, dst / sname)

        total_size = sum((SHARED_DIR / s).stat().st_size for s in set(wmap.values()))
        (dst / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": total_size}, "weight_map": wmap}, indent=2) + "\n"
        )

        # Build exact config.json quantization map
        cfg = json.loads(json.dumps(oq_cfg))
        q = dict(oq_quant)
        q["bits"] = exp_bits
        q["group_size"] = 64
        q["mode"] = "affine"
        # Update every switch_mlp entry (or ensure default + explicit entries match exp_bits)
        for k in list(q.keys()):
            if ".mlp.switch_mlp." in k and k.startswith("language_model.model.layers."):
                q[k] = {"bits": exp_bits, "group_size": 64, "mode": "affine"}
        # Ensure explicit entries for all 40 layers' switch_mlp
        for lid in range(40):
            for pn in ("gate_proj", "up_proj", "down_proj"):
                q[f"language_model.model.layers.{lid}.mlp.switch_mlp.{pn}"] = {
                    "bits": exp_bits, "group_size": 64, "mode": "affine"
                }
        # Apply trunk quantization entries
        for mod, qspec in trunk_qconfigs[trunk_name].items():
            q[mod] = qspec
        cfg["quantization"] = q
        (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        print(f"Assembled {dst} ({total_size/1e9:.2f} GB, exp={exp_bits}-bit, trunk={trunk_name})", flush=True)

    assemble("Qwen4-35B-A3B-Q4X-min", exp4_map, 4, "min")
    assemble("Qwen4-35B-A3B-Q4X-lean", exp4_map, 4, "lean")
    assemble("Qwen4-35B-A3B-Q3X-min", exp3_map, 3, "min")

    error_summary["top4_layers"] = sorted(top4_layers)
    error_summary["top6_layers"] = sorted(top6_layers)
    error_summary["elapsed_s"] = round(time.perf_counter() - t_start, 1)
    (BASE_OUT / "q4x_error_table.json").write_text(json.dumps(error_summary, indent=2) + "\n")
    print("\n=== BUILD COMPLETE ===", flush=True)
    print(json.dumps(error_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
