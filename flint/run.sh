#!/usr/bin/env bash
set -euo pipefail

# Flint — Qwen4-35B-A3B-Q4X-min launcher (Apple Silicon M3–M6, macOS 26.4+)
# Usage:
#   ./flint/run.sh                          # Serve OpenAI API on 127.0.0.1:8000 (vision ON, 1M context)
#   ./flint/run.sh --no-vision              # Serve text-only (--language-only, saves vision RAM)
#   ./flint/run.sh --port 8001              # Custom port
#   ./flint/run.sh --max-memory 35G         # Custom memory cap (default: 35G)
#   ./flint/run.sh --model-dir /path/to/dir # Use a local checkpoint directory (--offline)
#   ./flint/run.sh --prompt "Hello"         # One-shot CLI query against a running server on PORT

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

MODEL_ID="${FLINT_MODEL:-latentmode/Qwen4-35B-A3B-Q4X-min}"
MODEL_DIR="${FLINT_MODEL_DIR:-}"
DRAFT_MODEL="${FLINT_DRAFT_MODEL:-RadixArk/Qwen4-35B-A3B-Dflash2}"
PORT="${FLINT_PORT:-8000}"
API_KEY="${FLINT_API_KEY:-1234}"
MAX_MEM="${FLINT_MAX_MEMORY:-35G}"
LANG_ONLY=0
WEBUI=0
OFFLINE=0
PROMPT=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-vision|--language-only)
      LANG_ONLY=1; shift ;;
    --webui)
      WEBUI=1; shift ;;
    --offline)
      OFFLINE=1; shift ;;
    --model)
      MODEL_ID="$2"; shift 2 ;;
    --model-dir)
      MODEL_DIR="$2"; OFFLINE=1; shift 2 ;;
    --draft-model)
      DRAFT_MODEL="$2"; shift 2 ;;
    --port)
      PORT="$2"; shift 2 ;;
    --api-key)
      API_KEY="$2"; shift 2 ;;
    --max-memory)
      MAX_MEM="$2"; shift 2 ;;
    --prompt|-p)
      PROMPT="$2"; shift 2 ;;
    -h|--help)
      sed -n '3,11p' "$0"; exit 0 ;;
    *)
      echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

if [[ -n "$PROMPT" ]]; then
  python3 - "$PORT" "$API_KEY" "$MODEL_ID" "$PROMPT" <<'PY'
import json, sys, urllib.request
port, key, model, prompt = sys.argv[1:5]
payload = {
    "model": model,
    "messages": [{"role": "user", "content": prompt}],
    "max_tokens": 2048,
    "temperature": 0.0,
}
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/v1/chat/completions",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=300) as r:
    d = json.loads(r.read().decode("utf-8"))
msg = d["choices"][0]["message"]
if msg.get("reasoning_content"):
    print(f"[thinking]\n{msg['reasoning_content']}\n[/thinking]\n")
print(msg.get("content", ""))
tm = d.get("timings") or {}
if tm:
    print(
        f"\n--- {tm.get('predicted_per_second', 0):.1f} tok/s decode | "
        f"{tm.get('prompt_per_second', 0):.1f} tok/s prefill | "
        f"draft {tm.get('draft_n_accepted', 0)}/{tm.get('draft_n', 0)} ---",
        file=sys.stderr,
    )
PY
  exit 0
fi

EXTRA_ARGS=()
[[ -n "$MODEL_DIR" ]] && EXTRA_ARGS+=(--model-dir "$MODEL_DIR")
[[ "$OFFLINE" -eq 1 ]] && EXTRA_ARGS+=(--offline)
[[ "$LANG_ONLY" -eq 1 ]] && EXTRA_ARGS+=(--language-only)
[[ "$WEBUI" -eq 0 ]] && EXTRA_ARGS+=(--no-webui)

cd "$REPO_ROOT"
exec ./splash serve \
  --model "$MODEL_ID" \
  --draft-model "$DRAFT_MODEL" \
  --port "$PORT" \
  --api-key "$API_KEY" \
  --max-memory "$MAX_MEM" \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
