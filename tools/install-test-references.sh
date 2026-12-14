#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 2 ]]; then
    echo "Usage: bash tools/install-test-references.sh [cpu|cuda] [DESTINATION]" >&2
    exit 2
fi
backend="${1:-cpu}"
destination="${2:-$(cd "$(dirname "$0")/.." && pwd)/.venv-test-references}"
case "$backend" in
    cpu) channel=cpu ;;
    cuda) channel=cu130 ;;
    *) echo "Expected reference backend: cpu or cuda" >&2; exit 2 ;;
esac

# The caller owns the location; neither installation nor selection changes PATH.
if [[ -e "$destination" || -L "$destination" ]]; then
    echo "Destination already exists: $destination; use its Python or choose a new directory" >&2
    exit 1
fi
python3 -c 'import sys; sys.exit("Fixture packages require Python >=3.12; install python3.12 and python3.12-venv" if sys.version_info < (3, 12) else 0)'
venv="$(python3 -c 'import pathlib, sys; print(pathlib.Path(sys.argv[1]).resolve())' "$destination")"
python3 -m venv "$venv" >&2
"$venv/bin/python" -m pip install --no-cache-dir --only-binary=:all: \
    --index-url "https://download.pytorch.org/whl/$channel" "torch==2.13.0+$channel" >&2
"$venv/bin/python" -m pip install --no-cache-dir --only-binary=:all: \
    --index-url https://pypi.org/simple \
    -r "$(dirname "$0")/test-reference-requirements.txt" >&2
"$venv/bin/python" -m pip check >&2
# Imports need no device; the fixture recipes check runtime prerequisites.
"$venv/bin/python" -c 'import numpy, peft, safetensors, torch, huggingface_hub; from transformers import Gemma4ForCausalLM, Qwen3_5ForCausalLM, SmolLM3ForCausalLM' >&2
# xtask automatically finds the default destination. Custom installations can use:
printf 'export CLUMSY_TEST_PYTHON=%q\n' "$venv/bin/python"
