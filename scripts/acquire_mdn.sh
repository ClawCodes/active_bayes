#!/usr/bin/env bash
# Run only the acquire step for every MDN (regression) dataset x method x seed, in parallel.
#
# Each run writes acquired/<dataset>/<method>/<acq_id>/seed_<k>/order.npz, holding
# the pool points in acquisition order. Training at budget n then uses the first n rows.
#
# The budget is FRACTION of each dataset's pool (the pool is everything except the
# held-out test set), computed from the dataset itself:
#   heteroscedastic / multimodal: 960 of 1600, concrete: 494 of 824, energy: 368 of 614.
# BALD and bqbc rerun NUTS only every NUTS_REFIT_EVERY steps. When you train later, pass the
# same --acquisition.nuts_refit_every, or the acquisition id will not match.
#
# Usage (from the repository root):
#   bash scripts/acquire_mdn.sh
#   JOBS=6 SEEDS="0 1" METHODS="random variance" bash scripts/acquire_mdn.sh
#
# Per-run logs go to acquired/logs/<dataset>_<method>_seed<k>.log. Re-running is safe:
# finished orders are reused, and a larger FRACTION extends them instead of starting over.
set -euo pipefail
cd "$(dirname "$0")/.."

DATASETS=${DATASETS:-"heteroscedastic multimodal energy concrete"}
METHODS=${METHODS:-"bqbc BALD variance-hessian variance random"}  # slowest first
SEEDS=${SEEDS:-"0 1 2 3 4"}
FRACTION=${FRACTION:-0.6}
NUTS_REFIT_EVERY=${NUTS_REFIT_EVERY:-10}
CONFIG=${CONFIG:-configs/mdn_heteroscedastic_al.yaml}
NCPU=$(sysctl -n hw.ncpu 2>/dev/null || nproc)
JOBS=${JOBS:-$(( NCPU / 2 > 0 ? NCPU / 2 : 1 ))}
THREADS=${THREADS:-$(( NCPU / JOBS > 0 ? NCPU / JOBS : 1 ))}  # torch threads per job
ACQUIRED_ROOT=${ACQUIRED_ROOT:-acquired}
LOG_DIR=${LOG_DIR:-$ACQUIRED_ROOT/logs}

mkdir -p "$LOG_DIR"
rm -f "$LOG_DIR/failed.txt"

# Budget per dataset: floor(FRACTION * pool size), using the same data settings as CONFIG.
echo "Computing budgets (${FRACTION} of each pool)..."
BUDGETS=$(uv run python - "$CONFIG" "$FRACTION" $DATASETS <<'EOF'
import math, sys
from src.datasets import load_dataset
from src.experiment_config import ExperimentConfig
from src.pipeline import build_parser

config, fraction, *names = sys.argv[1:]
for name in names:
    args = build_parser().parse_args(
        ["--config", config, "--data.name", name, "--data.labels.n_labeled", "1"]
    ).as_dict()
    for key in ("steps", "overwrite", "config", "__path__"):
        args.pop(key, None)
    cfg = ExperimentConfig.from_dict(args)
    pool = len(load_dataset(cfg.data, cfg.seed).x_pool)
    print(name, max(math.floor(float(fraction) * pool), cfg.acquisition.warm_start), pool)
EOF
)
echo "$BUDGETS" | awk '{printf "  %-16s budget %5d of pool %5d\n", $1, $2, $3}'

run_one() {
  local dataset=$1 method=$2 seed=$3 budget=$4
  local log="$LOG_DIR/${dataset}_${method}_seed${seed}.log"
  local extra=()
  if [[ $method == BALD || $method == bqbc ]]; then
    extra=(--acquisition.nuts_refit_every "$NUTS_REFIT_EVERY")
  fi
  echo "[start] $dataset / $method / seed $seed (budget $budget)"
  local t0=$SECONDS
  # n_labeled only has to be <= max_budget to pass validation; acquire ignores it.
  if OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS PYTHONUNBUFFERED=1 \
    uv run python -m src.pipeline --config "$CONFIG" \
      --data.name "$dataset" --seed "$seed" \
      --acquisition.method "$method" --acquisition.max_budget "$budget" \
      --data.labels.n_labeled "$budget" "${extra[@]}" \
      --acquired_root "$ACQUIRED_ROOT" --steps '[acquire]' >"$log" 2>&1; then
    echo "[done]  $dataset / $method / seed $seed in $(( SECONDS - t0 ))s"
  else
    echo "[FAIL]  $dataset / $method / seed $seed, see $log"
    echo "$dataset $method $seed" >>"$LOG_DIR/failed.txt"
    return 1
  fi
}
export -f run_one
export CONFIG NUTS_REFIT_EVERY THREADS LOG_DIR ACQUIRED_ROOT

# One line per job: dataset method seed budget. Methods are outermost so slow jobs start first.
jobs_list=$(
  for method in $METHODS; do
    for seed in $SEEDS; do
      echo "$BUDGETS" | while read -r dataset budget _; do
        echo "$dataset $method $seed $budget"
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
