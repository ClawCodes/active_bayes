#!/bin/bash
# Submit the classification transfer study for one dataset as four chained arrays:
#   acquire_cpu (random, GP) + acquire_gpu (ssvae-bald)  ->  train_cpu (gpc) + train_gpu (ssvae)
# Train arrays start once both acquire arrays have ended (afterany); a train task whose
# acquisition is missing exits with code 3, so rerunning this script later finishes it.
#
# Usage (from the repository root on CHPC):
#   uv run python scripts/cls_tasks.py --datasets fashion_mnist
#   bash slurm/submit_cls.sh fashion_mnist
# Override resources with environment variables, e.g. to use the dlair A100 node:
#   GPU_ACCT=cs6953-gpu-np GPU_PART=dlair-gpu-np GPU_QOS=cs6953-gpu-np GPU_TIME=3-00:00:00 GPU_LIMIT=4 \
#     bash slurm/submit_cls.sh fashion_mnist
set -euo pipefail
DATASET=${1:?usage: submit_cls.sh <dataset>}
T=tasks/$DATASET
GPU_ACCT=${GPU_ACCT:-soc-gpu-np}; GPU_PART=${GPU_PART:-soc-gpu-np}; GPU_QOS=${GPU_QOS:-soc-gpu-np}
GPU_TIME=${GPU_TIME:-08:00:00}; GPU_LIMIT=${GPU_LIMIT:-8}
CPU_ACCT=${CPU_ACCT:-notchpeak-shared-short}; CPU_PART=${CPU_PART:-notchpeak-shared-short}; CPU_QOS=${CPU_QOS:-notchpeak-shared-short}
CPU_TIME=${CPU_TIME:-02:00:00}; CPU_LIMIT=${CPU_LIMIT:-8}

mkdir -p logs/slurm
GPU="--account=$GPU_ACCT --partition=$GPU_PART --qos=$GPU_QOS --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=$GPU_TIME"
CPU="--account=$CPU_ACCT --partition=$CPU_PART --qos=$CPU_QOS --cpus-per-task=4 --mem=16G --time=$CPU_TIME"

submit() {  # submit <task file> <resources> <limit> <name> [extra sbatch args]
  local file=$1 res=$2 limit=$3 name=$4; shift 4
  local n; n=$(grep -c . "$file")
  # shellcheck disable=SC2086
  sbatch --parsable $res "$@" --array=0-$((n - 1))%"$limit" --job-name="$name" \
    --export=ALL,TASKS="$file" slurm/task_array.sbatch
}

acq_cpu=$(submit "$T/acquire_cpu.txt" "$CPU" "$CPU_LIMIT" "acq-cpu-$DATASET")
acq_gpu=$(submit "$T/acquire_gpu.txt" "$GPU" "$GPU_LIMIT" "acq-gpu-$DATASET")
dep="--dependency=afterany:${acq_cpu}:${acq_gpu}"
train_cpu=$(submit "$T/train_cpu.txt" "$CPU" "$CPU_LIMIT" "train-cpu-$DATASET" "$dep")
train_gpu=$(submit "$T/train_gpu.txt" "$GPU" "$GPU_LIMIT" "train-gpu-$DATASET" "$dep")
echo "acquire: cpu=$acq_cpu gpu=$acq_gpu   train: cpu=$train_cpu gpu=$train_gpu"
echo "watch with: squeue -u \$USER    logs in logs/slurm/"
