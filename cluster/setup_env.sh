#!/bin/bash
# One-time setup on a login node: a Python 3.12 venv with the laptop's pinned packages.
# The nodes ship Python 3.10, but numpy 2.3 / pandas 3.0 need >= 3.11, so uv supplies 3.12.
#
#   bash cluster/setup_env.sh                  # creates $HOME/venv_qcec
#   VENV=$HOME/other_venv bash cluster/setup_env.sh
set -euo pipefail

REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}
VENV=${VENV:-$HOME/venv_qcec}

if ! command -v uv >/dev/null 2>&1; then
    python3 -m pip install --user --upgrade uv
    export PATH="$HOME/.local/bin:$PATH"
fi

uv python install 3.12
uv venv --python 3.12 "$VENV"
# CPU-only torch: the default Linux wheel bundles CUDA and is many times larger.
uv pip install --python "$VENV/bin/python" --index-url https://download.pytorch.org/whl/cpu torch==2.10.0
uv pip install --python "$VENV/bin/python" -r "$REPO/cluster/requirements.txt"

"$VENV/bin/python" - <<'EOF'
import sys
import mqt.core, mqt.qcec, numpy, qiskit, sb3_contrib, stable_baselines3, torch
print("python", sys.version.split()[0])
for m in (qiskit, mqt.core, mqt.qcec, numpy, torch, stable_baselines3, sb3_contrib):
    print(f"  {m.__name__:18s} {m.__version__}")
EOF
echo "venv ready: $VENV"
