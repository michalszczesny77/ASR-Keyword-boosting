#!/usr/bin/env bash

set -euo pipefail

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DISABLE_SAFETENSORS_CONVERSION=1 ./.venv/bin/python -m src.glclap.training.smoke --config configs/glclap/base/frozen_base_mvp.yaml --mode real
