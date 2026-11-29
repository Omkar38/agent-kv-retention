#!/usr/bin/env bash
# Prepare Week 9 Python environment on SeaWulf's MILAN login node.
# All installed packages and caches remain under $SCRATCH_ROOT/results.
set -euo pipefail

# Defaults to the invoking user's scratch. Override SCRATCH_ROOT to relocate.
ROOT="${SCRATCH_ROOT:-/gpfs/scratch/$USER}"
RESULTS="$ROOT/results"
REPO="$ROOT/agent-kv-retention"
VENV="$RESULTS/venv"

mkdir -p "$RESULTS/pip_cache" "$RESULTS/hf_cache" "$RESULTS/torch_cache" "$RESULTS/tmp" "$RESULTS/cache"
export PIP_CACHE_DIR="$RESULTS/pip_cache"
export HF_HOME="$RESULTS/hf_cache"
export TORCH_HOME="$RESULTS/torch_cache"
export TMPDIR="$RESULTS/tmp"
export XDG_CACHE_HOME="$RESULTS/cache"

# 'module' is a shell function supplied by the login profile, so it vanishes
# when this script is run non-interactively (bash setup_week9.sh, cron, nohup).
# Bootstrap it rather than failing with "module: command not found".
if ! type module >/dev/null 2>&1; then
    for init in /etc/profile.d/modules.sh "${MODULESHOME:-/usr/share/Modules}/init/bash"; do
        if [[ -f "$init" ]]; then
            # SeaWulf's module init sources /etc/sysconfig/modules/init.sh,
            # which reads ENABLE_LMOD without defining it. Under 'set -u' that
            # is fatal, so relax nounset across the source only.
            set +u
            # shellcheck disable=SC1090
            . "$init"
            set -u
            break
        fi
    done
fi
if ! type module >/dev/null 2>&1; then
    echo "ERROR: environment modules unavailable; cannot select a Python." >&2
    exit 1
fi

if [[ ! -f "$REPO/week4/requirements.txt" ]]; then
    echo "ERROR: clone week9-cost-calibration into $REPO first." >&2
    exit 1
fi

# python/3.11.2 on Milan is built WITHOUT the ssl module, so pip cannot reach
# PyPI under it ("Can't connect to HTTPS URL because the SSL module is not
# available"). python/3.12.0 carries OpenSSL 3.5.8 and works. Keep this module
# identical in setup and the batch script, or the venv will not match the job.
set +u
module load python/3.12.0
set -u

python3 --version
python3 -c 'import ssl; print("ssl:", ssl.OPENSSL_VERSION)'
python3 -m venv "$VENV"
"$VENV/bin/python" -m pip install --upgrade pip wheel setuptools
"$VENV/bin/python" -m pip install -r "$REPO/week4/requirements.txt"

# GPU-capable Linux PyTorch wheel. Driver requirements must be satisfied.
"$VENV/bin/python" -m pip install \
    "torch==2.4.1" \
    "transformers>=4.44,<5" \
    "accelerate>=0.34" \
    "huggingface_hub>=0.25"

cd "$REPO"
"$VENV/bin/python" -m unittest discover -s tests -p 'test_calibration.py' -v
"$VENV/bin/python" -m pip freeze > "$RESULTS/week9_setup_packages.txt"

echo
echo "Setup complete. Python: $VENV/bin/python"
echo "All generated files/caches: $RESULTS"
echo "Next: bash $REPO/seawulf/stage_week9_model.sh"
