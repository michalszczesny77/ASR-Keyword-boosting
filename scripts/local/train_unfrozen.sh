#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

if [[ ! -x ".venv/bin/python" ]]; then
  echo "Missing .venv/bin/python. Create the virtualenv before running training."
  exit 1
fi

if [[ " $* " == *" --local-files-only "* ]]; then
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  export DISABLE_SAFETENSORS_CONVERSION=1
fi

exec ./.venv/bin/python -m src.glclap.training.main_unfrozen --config configs/glclap/base/unfrozen_base_mvp.yaml "$@"
