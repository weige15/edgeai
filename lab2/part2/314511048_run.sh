#!/usr/bin/env bash
# Part 2 entry point: install packages, compress + evaluate Case 1-4 one after another on one GPU,
# and print only the compression ratio and PPL of each case. Full logs go to logs/.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PYTHON="${PYTHON:-python3}"
mkdir -p logs

"$PYTHON" -m pip install -r requirements.txt > logs/pip_install.log 2>&1 || {
  echo "pip install failed, see logs/pip_install.log"; exit 1; }

for c in 1 2 3 4; do
  # --rate is required by run_eval.py with --case; each case module holds its own fixed settings
  "$PYTHON" run_eval.py --case "$c" --rate 0 > "logs/case${c}.txt" 2> "logs/case${c}_stderr.log"
  status=$?
  ppl=$(sed -n 's/^ppl: //p' "logs/case${c}.txt")
  rate=$(sed -n 's/^comp_rate: //p' "logs/case${c}.txt")
  echo "Case ${c}"
  if [ "$status" -ne 0 ] || [ -z "$ppl" ]; then
    echo "FAILED (exit ${status}), see logs/case${c}_stderr.log"
  else
    echo "Compression Ratio: ${rate}"
    printf 'PPL: %.2f\n' "$ppl"
  fi
  echo
done
