#!/usr/bin/env bash
# Download an open-weight 7B model into scratch/results BEFORE the GPU job.
# This may require many GB of disk/network. Do not run on a compute node.
set -euo pipefail

ROOT="${SCRATCH_ROOT:-/gpfs/scratch/$USER}"
RESULTS="$ROOT/results"
PY="$RESULTS/venv/bin/python"
# Llama 3.1 is the model the cost model is meant to describe and the one the
# literature we compare against reports, so it is the default. meta-llama/* is
# GATED: accept the license at huggingface.co/meta-llama/Llama-3.1-8B and export
# HF_TOKEN before running, or this download fails with 401/403.
#
# Qwen/Qwen2.5-7B (Apache-2.0, ungated) remains available as a fallback:
#   WEEK9_MODEL_ID=Qwen/Qwen2.5-7B bash seawulf/stage_week9_model.sh
MODEL_ID="${WEEK9_MODEL_ID:-meta-llama/Llama-3.1-8B}"
MODEL_DIR="$RESULTS/models/$(basename "$MODEL_ID")"

if [[ ! -x "$PY" ]]; then
    echo "ERROR: run seawulf/setup_week9.sh first." >&2
    exit 1
fi

mkdir -p "$RESULTS/models" "$RESULTS/hf_cache"
export HF_HOME="$RESULTS/hf_cache"
export XDG_CACHE_HOME="$RESULTS/cache"

# HF_HOME is deliberately redirected to scratch so no weights or caches land in
# the home quota. The side effect is that huggingface_hub then looks for the
# cached login token at $HF_HOME/token and will not find one written by
# 'huggingface-cli login' under $HOME. Point it back at the real file.
DEFAULT_TOKEN_PATH="$HOME/.cache/huggingface/token"
if [[ -z "${HF_TOKEN:-}" && -z "${HF_TOKEN_PATH:-}" && -f "$DEFAULT_TOKEN_PATH" ]]; then
    export HF_TOKEN_PATH="$DEFAULT_TOKEN_PATH"
fi
if [[ -n "${HF_TOKEN:-}" ]]; then
    echo "Auth: using HF_TOKEN from the environment"
elif [[ -n "${HF_TOKEN_PATH:-}" ]]; then
    echo "Auth: using token file $HF_TOKEN_PATH"
else
    echo "Auth: no token configured; gated repositories will fail" >&2
fi

# Download on the login node only when allowed by SeaWulf network policy.
# To use a separately staged model instead, put its HF config and weights
# under MODEL_DIR and skip this script.
"$PY" - "$MODEL_ID" "$MODEL_DIR" "$RESULTS" <<'PY'
import json
import pathlib
import sys
from huggingface_hub import snapshot_download

model_id, model_dir, results = sys.argv[1:]
dest = pathlib.Path(model_dir)
dest.mkdir(parents=True, exist_ok=True)
try:
    local_path = snapshot_download(repo_id=model_id, local_dir=str(dest))
except Exception as exc:  # noqa: BLE001 - message quality matters more here
    text = f"{type(exc).__name__}: {exc}"
    if any(k in text for k in ("401", "403", "gated", "awaiting", "restricted")):
        raise SystemExit(
            f"Access denied for {model_id}.\n"
            "meta-llama/* repositories are gated. Accept the license at\n"
            f"  https://huggingface.co/{model_id}\n"
            "then export a token with read access before rerunning:\n"
            "  export HF_TOKEN=hf_...\n"
            "Or fall back to the ungated model:\n"
            "  WEEK9_MODEL_ID=Qwen/Qwen2.5-7B bash seawulf/stage_week9_model.sh\n"
            f"\nunderlying error: {text}"
        ) from exc
    raise
if not (dest / "config.json").is_file():
    raise RuntimeError("Downloaded model is missing config.json")
manifest = {
    "source_model_id": model_id,
    "local_model_dir": str(dest),
    "downloaded_or_verified_location": str(local_path),
    "note": "Report measured throughput against THIS model id; it is not transferable between architectures or parameter counts.",
}
(pathlib.Path(results) / "week9_model_source.json").write_text(
    json.dumps(manifest, indent=2) + "\n"
)
print("Model staged:", dest)
PY

# Confirm the weights really landed on scratch and that nothing of consequence
# was written to the home quota, which is small and shared.
case "$MODEL_DIR" in
    /gpfs/scratch/*) ;;
    *) echo "WARNING: model dir $MODEL_DIR is not under /gpfs/scratch" >&2 ;;
esac
echo "Model dir:  $MODEL_DIR  ($(du -sh "$MODEL_DIR" 2>/dev/null | cut -f1))"
echo "HF cache:   $HF_HOME  ($(du -sh "$HF_HOME" 2>/dev/null | cut -f1))"
echo "Home usage: $(du -sh "$HOME/.cache/huggingface" 2>/dev/null | cut -f1 || echo n/a) in ~/.cache/huggingface"
echo "Weight files: $(find "$MODEL_DIR" -name '*.safetensors' 2>/dev/null | wc -l) safetensors shards"
