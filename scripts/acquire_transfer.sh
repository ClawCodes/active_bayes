#!/usr/bin/env bash
# Acquire step for the regression transfer study, in parallel: dataset x method x seed.
#
# Each dataset uses configs/mdn_<dataset>_transfer.yaml (written by scripts/select_mdn.py),
# which sets the warm start (2.5% of the pool), the budget (25% of the pool) and the
# CV-selected MDN settings that the mdn-bald ensemble members use.
#
# Usage (from the repository root):
#   bash scripts/acquire_transfer.sh
#   DATASETS="heteroscedastic" SEEDS="0" METHODS="mdn-bald" bash scripts/acquire_transfer.sh
#
# Logs: acquired/logs/transfer/<dataset>_<method>_seed<k>.log. Re-running is safe:
# finished orders are reused and interrupted ones resume from their last checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."

DATASETS=${DATASETS:-"homoscedastic heteroscedastic multimodal concrete energy"}
METHODS=${METHODS:-"mdn-bald variance random"}  # slowest first
SEEDS=${SEEDS:-"0 1 2 3 4"}
NCPU=$(sysctl -n hw.ncpu 2>/dev/null || nproc)
JOBS=${JOBS:-$(( NCPU / 2 > 0 ? NCPU / 2 : 1 ))}
THREADS=${THREADS:-$(( NCPU / JOBS > 0 ? NCPU / JOBS : 1 ))}  # torch threads per job
ACQUIRED_ROOT=${ACQUIRED_ROOT:-acquired}
LOG_DIR=${LOG_DIR:-$ACQUIRED_ROOT/logs/transfer}

for dataset in $DATASETS; do
  [[ -f configs/mdn_${dataset}_transfer.yaml ]] || {
    echo "Missing configs/mdn_${dataset}_transfer.yaml; run scripts/select_mdn.py first." >&2; exit 1; }
done
mkdir -p "$LOG_DIR"
rm -f "$LOG_DIR/failed.txt"

run_one() {
  local dataset=$1 method=$2 seed=$3
  local log="$LOG_DIR/${dataset}_${method}_seed${seed}.log"
  echo "[start] $dataset / $method / seed $seed"
  local t0=$SECONDS
  if OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS PYTHONUNBUFFERED=1 \
    uv run python -m src.pipeline --config "configs/mdn_${dataset}_transfer.yaml" \
      --seed "$seed" --acquisition.method "$method" \
      --acquired_root "$ACQUIRED_ROOT" --steps '[acquire]' >"$log" 2>&1; then
    echo "[done]  $dataset / $method / seed $seed in $(( SECONDS - t0 ))s"
  else
    echo "[FAIL]  $dataset / $method / seed $seed, see $log"
    echo "$dataset $method $seed" >>"$LOG_DIR/failed.txt"
    return 1
  fi
}
export -f run_one
export THREADS LOG_DIR ACQUIRED_ROOT

jobs_list=$(
  for method in $METHODS; do
    for seed in $SEEDS; do
      for dataset in $DATASETS; do
        echo "$dataset $method $seed"
      done
    done
  done
)
n_jobs=$(echo "$jobs_list" | wc -l | tr -d ' ')
echo "Running $n_jobs acquisitions, $JOBS at a time, $THREADS threads each. Logs: $LOG_DIR/"

status=0
echo "$jobs_list" | xargs -P "$JOBS" -L 1 bash -c 'run_one "$@"' _ || status=$?

if [[ -s $LOG_DIR/failed.txt ]]; then
  echo "$(wc -l <"$LOG_DIR/failed.txt" | tr -d ' ') run(s) failed (listed in $LOG_DIR/failed.txt):"
  cat "$LOG_DIR/failed.txt"
  exit 1
fi
echo "All $n_jobs acquisitions finished."
exit $status
