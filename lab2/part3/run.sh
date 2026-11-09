#!/usr/bin/env bash
# Part 3 entry point: install packages, quantize Qwen3-4B with AdaptQuant (weights + activations,
# shipped thresholds.json, no calibration on Qwen3-4B), evaluate WikiText-2 PPL and the bit rate.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PYTHON="${PYTHON:-python3}"
mkdir -p logs
"$PYTHON" -m pip install -r requirements.txt > logs/pip_install.log 2>&1 || {
  echo "pip install failed, see logs/pip_install.log"; exit 1; }
"$PYTHON" run_part3.py --mode adaptquant --thresholds thresholds.json > logs/result.txt 2> logs/stderr.log || {
  echo "run failed, see logs/stderr.log"; exit 1; }
cat logs/result.txt
