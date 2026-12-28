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
  turn. Qwen3.8-Flash-Next is the exception: leave the option out. Models that
  cannot turn thinking off (Muse Glimmer, Mistral 5 Nano) reason at their least
  effort when asked for `none`.
- Sampling: Claude Code sends no sampling settings, so a request gets the
  model's published ones. To set more, such as `presence_penalty=1.5` (which
  keeps long tool loops from repeating themselves), put the fields in the
  request body through a proxy; with llama-swap that is its `setParams`.
- `--max-context 262144`: the context Claude Code may fill. Lower it when the
  model leaves little memory for the cache; 131072 is plenty for most sessions.
  For a model that loads whole, a value the Mac cannot hold is refused before
  its weights load.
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
| Muse-Glimmer-1.5-30B | `meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K` |
| Mistral-5-Nano | `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF:IQ3_XXS` |

Qwen3.8-27B includes Ternary Bonsai 2 and 2.5, with vision:
`prism-ml/Ternary-Bonsai-2.5-27B-GGUF:PQ2_0` (7.2 GB).
Qwen4-35B-A3B also loads [oQh v2](docs/models.md#oqh-v2) checkpoints.
Mistral 5 Nano also reads images, and its context goes to 1M tokens where
memory permits.

Each model loads in many sizes, 1-bit to 8-bit GGUF and 2-bit to 8-bit MLX,
so smaller Macs can run a smaller version. Full list: [models](docs/models.md).

`splaude list` shows the installed models and their sizes, and
`splaude remove MODEL` deletes one.

Splash also loads AWQ, GPTQ, AutoRound and compressed-tensors checkpoints,
block-scaled FP8 and 16-bit weights, and applies a PEFT LoRA adapter at run
time with `--lora DIR` ([LoRA adapters](docs/models.md#lora-adapters)).

## Performance

Speed bars: Splaude (Splash + Claude Code) vs plain llama.cpp, same model and
weights (Qwen3.8-27B UD-Q4_K_XL), measured on Splash 1.4.0 (2026-10-21). Details: [comparison](docs/claude-code-benchmarks.md).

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

Every option is off unless you set it. Splaude also has faster Q6_K decoding: 11 to 13% less GPU time per decode step at one to four requests.

**For Claude Code**

| Option | What it does | Upstream |
|---|---|---|
| `--accept-any-model` | Serves every model name Claude Code asks for, including its title and summary requests, with the loaded model. | Splaude only |
| `--keep-replies` | Keeps a reply's last state so a memory reclaim writes it to the SSD cache instead of dropping it. | Splaude only |
| `--hold-replies DURATION` | Also holds that state for a while, so reclaims take other states first. Implies `--keep-replies`. | Splaude only |

**For supervisors and proxies**

| Option | What it does | Upstream |
|---|---|---|
| `--engine-failure exit` | Exit when the engine fails, so the supervisor restarts it. | Splaude only |
| `--spawn-guard COMMAND` | Run a check before every engine start. | Splaude only |
| `--llama-cpp-compat` | llama.cpp-style `/slots`, `/props` and `id_slot`, for proxies such as [llama-swap](https://github.com/pcvelz/llama-swap-macos-extended). | Splaude only |
| `-m` / `--model-file PATH` | Report which model file is served. | Splaude only |
| (relaunch) | A new engine starts only after the old one exits. | merged, [#616](https://github.com/incoai/splash/pull/616) |

**For model files**

| Option | What it does | Upstream |
|---|---|---|
| `--ple FILE` | With `--model-dir`, load a Qwen4-35B-A3B or Qwen3.8-Flash-Next GGUF's n-gram table from another GGUF file, such as Unsloth's Q8_0 table under a quant that ships an IQ4_NL one, as llama.cpp's `--ple` does. | open PR, [#1069](https://github.com/incoai/splash/pull/1069) |

## More

Splaude is Splash with the options above, so everything else in Splash applies
unchanged: [API](docs/api.md), [settings](docs/server.md),
[performance](docs/performance.md), [how it works](https://inco.ai/blog/splash/).

- [What's new in Splaude 1.10.3](https://github.com/pcvelz/splaude/releases/tag/1.10.3)
- [What's new in Splaude 1.10.2](https://github.com/pcvelz/splaude/releases/tag/1.10.2)
- [Documentation](docs/README.md): configuration, API, internals, building, and testing.
- [Issues and feedback](https://github.com/incoai/splash/issues)

## License

Apache-2.0; see [third-party notices](THIRD_PARTY_NOTICES). Model weights keep their own licenses.
