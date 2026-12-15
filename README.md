# Splaude

Splaude is Claude Code, the AI coding assistant in your terminal, on Splash, a
fast engine that runs AI models on your own Mac or MacBook. Private: nothing
leaves your machine.

## Get started

1. Install:

```bash
brew install pcvelz/tap/splaude
```

2. Run:

```bash
splaude
```

Claude does the rest: it picks the models that fit your Mac, you choose one,
and Splaude downloads it, starts Splash and opens Claude Code on it. From then
on `splaude` just opens Claude Code; `splaude setup` starts over.

Rather set it up yourself? See [Manual installation](#manual-installation).

## How it works

[![Splaude: Claude Code on Splash, compared with llama.cpp](docs/images/how-it-fits.svg)](https://pcvelz.github.io/splaude/claude-code-overview.html)

Splaude is a fork of [Splash](https://github.com/incoai/splash), a local inference
engine for Apple silicon, with the server options
[Claude Code](https://docs.anthropic.com/en/docs/claude-code) needs. Start one
server, point Claude Code at it, and the full harness runs locally: the tool
loop, hooks, subagents and long contexts. No API key, and no tokens leave the
machine. Against llama.cpp on the same model and Mac, it decodes up to 4x as
fast and prefills over 2x as fast, and it runs models larger than memory by
loading unused weights from the SSD on demand
([comparison](docs/claude-code-benchmarks.md)).

## Engine optimizations ported from Flint (latentmode/flint)

1. **Apple9 Hybrid `GgufMatrix` + `GgufStaged` + `GgufRegister` Dispatch (`M3/M4`):**
   - Added a hardware-independent simdgroup-staged Metal 4 `matmul2d` path (`matrix_sums_stage`, `_m8/_m16/_m32/_m48/_m64`, aliased onto `Shared::parts[sg]` with zero extra threadgroup memory).
   - Routes narrow/tall projections (`n <= 512 && k >= 1024`, including all 81 HyperConnection `down` `256×8192` projections and `DFlashDraft` `512×2048`/`256×2048` projections) to `GgufMatrix`, small-K projections (`k <= 512`, all 81 HyperConnection `up` `8192×256`) to `GgufStaged` (`Plain`), and wide projections (`GDN qkvz`, `QSA qkv`, output projections, `lm_head`) to `GgufRegister` (`Table16`).
   - Unlocks fused `EpHyperLow` inside `gguf_matrix_l_m8`, eliminating **162 dispatches/step**.
2. **Fused `moe_combine` into `hyper_connection_combine_norm` (All M3/M4/M5/M6):**
   - `hyper_connection_moe_combine_norm_{quarters,loaded}_{2048,2560}` combines routed + shared expert outputs in a `4 KB` threadgroup buffer directly inside the next mix norm, eliminating **39 `moe_combine` dispatches/step** and the `h.branch` DRAM round-trip (**bit-exact**).
3. **3-Row Column GEMV Tile (`gguf_column3_*`) & Apple9 Pro MoE K-Partition Calibration:**
   - Adds a 3-row register GEMV tile (`+9.5%` faster `3:8` decode steps) and calibrates MoE K-partitions (`2/2` at `R=2, 3`; `2/1` at `R=4, 8, 16`) for 14–24 core Apple9 GPUs (`KernelCalibration.hpp`).
4. **Qwen4 `98,304`-Token `DraftVocabulary` + Fused `draft_conv_table16` (All M3/M4/M5/M6):**
   - Verified `0` pure-ASCII tokens in `[98304, 148288)` in Qwen4's `tiktoken.model`; shrinking the draft `lm_head` from `148,288` → `98,304` cuts **33.6%** (`-70 MB/cycle`) with automatic lossless fallback to `248,000` on CJK/multilingual text.
   - Fuses Prepare-stage `draft_conv` with `Table16` layout packing (`draft_conv_table16`), eliminating **10 `decode_linear_gguf_prepare` dispatches/cycle** (**−1.03 ms/cycle / +4.1%**).

---

## Benchmarks (20-core M4 Pro, [`latentmode/Qwen4-35B-A3B-Q4X-min`](https://huggingface.co/latentmode/Qwen4-35B-A3B-Q4X-min))

| Benchmark | Upstream Splash 1.7.8 | **Flint** | Gain |
|---|---:|---:|---:|
| `decode-profile` B1 `--plain 8` | ~24.2 ms (920 dispatches) | **21.74 ms (719 dispatches)** | **−201 dispatches, +11.3%** |
| 1-lane step costs (`3:8` / `8:8` / `9:16` / `16:16`, nominal) | 22.95 / 26.70 / 33.79 / 39.54 ms | **20.95 / 25.04–25.32 / 31.58–31.84 / 35.13–35.60 ms** | **+9.5% / +5.5–6.6% / +6.1–7.0% / +11.1–12.5%** |
| `code_greedy` (1024 tok, nominal thermal) | 143.7–148.3 tok/s med | **158.5–164.3 med** (peak **166.9**; **181.4** short CLI) | **+10% to +14%** |
| `prose_greedy` (1024 tok, nominal thermal) | 89.8–91.3 tok/s med | **99.5–106.9 med** (peak **110.3**) | **+11% to +17%** |
| 108K / 213K context prefill & decode | — | **724.8 / 699.9 prefill, 89.0 / 90.9 decode** | 100% needle recall |

> **Verification:** All 7 Metal/engine test suites pass (`draft-vocabulary`, `draft-attention`, `draft-selector`, `qwen4-kernels`, `gguf-projection`, `gguf-moe`, and `decode-profile --warmups on --serving-check on` with **0 runtime pipelines** created while serving).

### Measured & Rejected Experiments
- **4-bit `lm_head` (`af4g64` vs `af5g64`):** Only saved `~0.27 ms/cycle` (`~1.0%`) while doubling `lm_head` error and dropping DFlash2 acceptance `2.55 → 2.25 tok/cycle` (`-11.8%`, ~10% slower net). Kept `af5g64`.
- **Single-TG fused MoE `select + group`:** Passed `gguf-moe` bit-for-bit, but lost fixed-row ABBA by `+0.37 ms/cycle` (1 GPU core running 8 rows sequentially vs 8 cores running `select` in parallel + 1 TG `group`). Reverted.
- **General-domain DFlash2 fine-tune:** On 211 general sequences, `Q4X-min`'s 95.9% BF16 alignment left no general-domain gap over `RadixArk`; the MLX distillation pipeline is preserved in [`flint/dflash_distill/`](flint/dflash_distill/) for private domain-specific corpora.

---

## Manual installation

Needs an Apple M3 or newer with macOS 26.4 or later. Start the server with a
model that fits your Mac (table below) and the settings Claude Code needs. This
is Qwen3.8-27B as we run it:

```bash
splaude serve --model unsloth/Qwen3.8-27B-GGUF:UD-Q6_K_XL \
  --accept-any-model --reasoning-effort none \
  --max-context 262144 --kv-format int8 --idle-release off
```

What each setting does:

- `--model owner/repo:QUANT`: the GGUF to serve, downloaded on the first start.
- `--accept-any-model`: Claude Code asks for several model names (its title and
  summary calls too); every one is answered with the loaded model.
- `--reasoning-effort none`: no thinking on Claude Code's turns; in our runs
  thinking never rescued a stuck tool loop on Qwen3.8-27B and only slowed every
  turn. Qwen3.8-Flash-Next is the exception: leave the option out.
- Sampling: Claude Code sends no sampling settings, so a request gets the
  model's published ones. To set more, such as `presence_penalty=1.5` (which
  keeps long tool loops from repeating themselves), put the fields in the
  request body through a proxy; with llama-swap that is its `setParams`.
- `--max-context 262144`: the context Claude Code may fill. Lower it when the
  model leaves little memory for the cache; 131072 is plenty for most sessions.
- `--kv-format int8`: halves the memory of the context cache.
- `--idle-release off`: keeps the model loaded between turns, so the next
  turn starts at once.
- Flash-Next only: add `--sparse-kv-memory 1200M` (its sparse-attention cache),
  and start Claude Code with `MAX_THINKING_TOKENS=4096` in its environment.

Pick the `--model` for your Mac's memory:

| Your Mac | Model | Download | Where this comes from |
|---|---|---|---|
| 24 GB | `unsloth/Qwen3.8-27B-GGUF:UD-IQ3_XXS` | 16 GB | Splash's pick for this size |
| 36 GB | `unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M` | 21 GB | Splash's pick for this size |
| 48 GB | `unsloth/Qwen3.8-27B-GGUF:UD-Q6_K_XL` | 26 GB | runs our own Claude Code sessions |
| 48 GB | `unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q4_K_XL` | 111 GB | runs our own Claude Code sessions; experts stream from the SSD |
| 64 GB | `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S` | 84 GB | the quant Splash's maintainer moved to over 2-bit; community reports, not our own runs |
| 96 GB or more | `unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q4_K_XL` | 111 GB | the quant we run, on Macs with room for most of it; community reports; take IQ3_S when speed matters more than reliability |

A model larger than memory still runs: Splash keeps the experts it is not using
on the SSD and streams them in. The price is decode speed: on one Mac, the
111 GB UD-Q4_K_XL decodes at about 15 tokens per second against 43 for the 84 GB
IQ3_S, and the more memory you have, the less streams. Qwen3.8-27B is the better
choice on smaller Macs; we have not run Flash-Next below the sizes in the table.

When it prints `Ready`, start Claude Code in a second terminal:

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8000 ANTHROPIC_AUTH_TOKEN=local \
API_TIMEOUT_MS=86400000 CLAUDE_STREAM_IDLE_TIMEOUT_MS=86400000 \
CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK=1 \
claude
```

`ANTHROPIC_BASE_URL` points Claude Code at Splaude; the token can be any value,
it only skips the login. The timeouts let Claude Code wait out a long first
prompt. `splaude claude` starts Claude Code with exactly these set.

## Models

The list is short because each model is tuned individually: it comes with a
small helper model that guesses the next words ahead, and GPU code written for
that model's exact shape.

![Supported models, sized by total and active parameters](docs/images/supported-models.svg)

| Model | Example |
|---|---|
| Qwen3.8-Flash-Next | `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S` |
| Qwen4-35B-A3B | `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` |
| Qwen3.8-27B | `unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M` |
| Qwen3.6-35B-A3B | `unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M` |
| Ornith-1.5-122B | `unsloth/Ornith-1.5-122B-GGUF:UD-Q4_K_XL` |
| Flint | `unsloth/flint-GGUF:UD-Q4_K_XL` |
| Inkling-2-Mini | `unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M` |

Qwen3.8-27B includes Ternary Bonsai 2 and 2.5, with vision:
`prism-ml/Ternary-Bonsai-2.5-27B-GGUF:PQ2_0` (7.2 GB).
Qwen4-35B-A3B also loads [oQh v2](docs/models.md#oqh-v2) checkpoints.

Each model loads in many sizes, 1-bit to 8-bit GGUF and 2-bit to 8-bit MLX,
so smaller Macs can run a smaller version. Full list: [models](docs/models.md).

Splash also loads AWQ, GPTQ, AutoRound and compressed-tensors checkpoints,
block-scaled FP8 and 16-bit weights, and applies a PEFT LoRA adapter at run
time with `--lora DIR` ([LoRA adapters](docs/models.md#lora-adapters)).

## Performance

Speed bars: Splaude (Splash + Claude Code) vs plain llama.cpp, same model and
weights (Qwen3.8-27B UD-Q4_K_XL). Details: [comparison](docs/claude-code-benchmarks.md).

### Decode speed

Tokens per second while generating about 500 tokens, with the prompt already
cached, at three context depths. Prose is free text; copy repeats text from the
prompt, as code edits do. Higher is better.

![Decode speed against llama.cpp](docs/images/decode-speed.svg)

Copy-heavy output: llama.cpp with its MTP draft is level or slightly ahead up to 20k context.

### Long prompts and memory

Claude Code sends large prompts: the system prompt, tool definitions and every
file it has read. Processing them is where a first turn spends its time.

![Cold 60k-token prompt and memory against llama.cpp](docs/images/prompt-and-memory.svg)

Processing speed at 60k: 177 tok/s on Splaude, 79.6 on llama.cpp.

### In a real Claude Code session

After the first turn, Claude Code's prompt stays in cache: every request reuses
98% or more of it, so the answer starts in 1.8 to 3.2 seconds.

![Time to first token on warm Claude Code turns](docs/images/claude-code-session.svg)

### Models larger than memory

A model does not have to fit in memory: Splaude streams the experts it is not
using from the SSD.

![Qwen3.8-Flash-Next memory: llama.cpp against Splaude](docs/images/larger-than-memory.svg)

## What Splaude adds

Every option is off unless you set it, so without them Splaude behaves like Splash.

**For Claude Code**

| Option | What it does | Upstream |
|---|---|---|
| `--accept-any-model` | Serves every model name Claude Code asks for, including its title and summary requests, with the loaded model. | Splaude only |

**For supervisors and proxies**

| Option | What it does | Upstream |
|---|---|---|
| `--engine-failure exit` | Exit when the engine fails, so the supervisor restarts it. | [#617](https://github.com/incoai/splash/pull/617) |
| `--spawn-guard COMMAND` | Run a check before every engine start. | [#637](https://github.com/incoai/splash/pull/637) |
| `--llama-cpp-compat` | llama.cpp-style `/slots`, `/props` and `id_slot`, for proxies such as [llama-swap](https://github.com/pcvelz/llama-swap-macos-extended). | [#638](https://github.com/incoai/splash/pull/638) |
| `-m` / `--model-file PATH` | Report which model file is served. | Splaude only |
| (relaunch) | A new engine starts only after the old one exits. | merged, [#616](https://github.com/incoai/splash/pull/616) |

**For model files**

| Option | What it does | Upstream |
|---|---|---|
| `--ple FILE` | With `--model-dir`, load a Qwen4-35B-A3B or Qwen3.8-Flash-Next GGUF's n-gram table from another GGUF file, such as Unsloth's Q8_0 table under a quant that ships an IQ4_NL one, as llama.cpp's `--ple` does. | Splaude only |

## More

Splaude is Splash with the options above, so everything else in Splash applies
unchanged: [API](docs/api.md), [settings](docs/server.md),
[performance](docs/performance.md), [how it works](https://inco.ai/blog/splash/).

Engine optimizations are ported from [latentmode/flint](https://github.com/latentmode/flint)
(Apache-2.0; its checkpoint builder [`flint/tools/build_q4x.py`](flint/tools/build_q4x.py)
and DFlash2 distillation pipeline [`flint/dflash_distill/`](flint/dflash_distill/)
are kept under `flint/`).

- [What’s new in Splash 1.8.2](docs/release-notes/1.8.2.md)
- [Documentation](docs/README.md): configuration, API, internals, building, and testing.
- [Issues and feedback](https://github.com/incoai/splash/issues)

## License

Apache-2.0; see [third-party notices](THIRD_PARTY_NOTICES). Model weights keep their own licenses.
