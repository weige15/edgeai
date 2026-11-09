#!/usr/bin/env bash
set -o pipefail
cd ~/lab2/part2
export CUDA_VISIBLE_DEVICES=0
PY=~/lab2/envs/part2/bin/python
echo "start $(date -Is)"
$PY -c "from huggingface_hub import snapshot_download; print(snapshot_download(\"Qwen/Qwen3-4B\"))"
echo "downloaded $(date -Is)"
$PY run_eval.py > results/base.txt 2> results/base_stderr.log
echo "exit=$? end $(date -Is)"
