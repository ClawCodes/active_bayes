#!/bin/bash
# Submit the classification transfer study for one dataset as 4 submissions (8 jobs):
#   CPU acquisitions (random, GP BALD)  : 1 packed job, all tasks inside it
#   ssvae-bald acquisitions             : array, one GPU per chain (the long tasks)
#   GP successors       (after both)    : 1 packed job
#   SSVAE successors    (after both)    : 1 packed job sharing one GPU
# Packing keeps the job count under per-user submit limits; the short tasks would
# waste scheduler time as separate jobs anyway.  Successor jobs start once both
# acquisition submissions have ended (afterany); a successor task whose acquisition
# is missing exits with code 3, so rerunning this script later finishes it (finished
# work is always skipped).
#
# Usage (from the repository root on CHPC):
#   uv run python scripts/cls_tasks.py --datasets fashion_mnist
#   bash slurm/submit_cls.sh fashion_mnist
# Override resources with environment variables, e.g. to use the dlair A100 node:
#   GPU_ACCT=cs6953-gpu-np GPU_PART=dlair-gpu-np GPU_QOS=cs6953-gpu-np bash slurm/submit_cls.sh fashion_mnist
# After adding acquirers to a finished study, SKIP_GPU_ACQ=1 leaves out the ssvae-bald array.
set -euo pipefail
DATASET=${1:?usage: submit_cls.sh <dataset>}
T=tasks/$DATASET
GPU_ACCT=${GPU_ACCT:-soc-gpu-np}; GPU_PART=${GPU_PART:-soc-gpu-np}; GPU_QOS=${GPU_QOS:-soc-gpu-np}
GPU_TIME=${GPU_TIME:-08:00:00}
CPU_ACCT=${CPU_ACCT:-notchpeak-shared-short}; CPU_PART=${CPU_PART:-notchpeak-shared-short}
CPU_QOS=${CPU_QOS:-notchpeak-shared-short}; CPU_TIME=${CPU_TIME:-04:00:00}
CPU_WORKERS=${CPU_WORKERS:-5}; GPU_WORKERS=${GPU_WORKERS:-4}

mkdir -p logs/slurm
GPU="--account=$GPU_ACCT --partition=$GPU_PART --qos=$GPU_QOS --gres=gpu:1 --time=$GPU_TIME"
CPU="--account=$CPU_ACCT --partition=$CPU_PART --qos=$CPU_QOS --time=$CPU_TIME"

pack() {  # pack <task file> <resources> <cpus> <mem> <workers> <name> [extra sbatch args]
  local file=$1 res=$2 cpus=$3 mem=$4 workers=$5 name=$6; shift 6
  # shellcheck disable=SC2086
  sbatch --parsable $res --cpus-per-task="$cpus" --mem="$mem" "$@" --job-name="$name" \
    --export=ALL,TASKS="$file",WORKERS="$workers" slurm/task_pack.sbatch
}
array() {  # array <task file> <resources> <cpus> <mem> <name> [extra sbatch args]
  local file=$1 res=$2 cpus=$3 mem=$4 name=$5; shift 5
  local n; n=$(grep -c . "$file")
  # shellcheck disable=SC2086
  sbatch --parsable $res --cpus-per-task="$cpus" --mem="$mem" "$@" --array=0-$((n - 1)) --job-name="$name" \
    --export=ALL,TASKS="$file" slurm/task_array.sbatch
}

acq_cpu=$(pack "$T/acquire_cpu.txt" "$CPU" $((2 * CPU_WORKERS)) 32G "$CPU_WORKERS" "acq-cpu-$DATASET")
if [[ -n "${SKIP_GPU_ACQ:-}" ]]; then  # ssvae-bald orders already complete: don't queue for GPUs to skip them
  acq_gpu=skipped
  dep="--dependency=afterany:${acq_cpu}"
else
  acq_gpu=$(array "$T/acquire_gpu.txt" "$GPU" 8 32G "acq-gpu-$DATASET")
  dep="--dependency=afterany:${acq_cpu}:${acq_gpu}"
fi
train_cpu=$(pack "$T/train_cpu.txt" "$CPU" $((2 * CPU_WORKERS)) 32G "$CPU_WORKERS" "train-cpu-$DATASET" "$dep")
train_gpu=$(pack "$T/train_gpu.txt" "$GPU" $((2 * GPU_WORKERS)) 48G "$GPU_WORKERS" "train-gpu-$DATASET" "$dep")
echo "acquire: cpu=$acq_cpu gpu=$acq_gpu   train: cpu=$train_cpu gpu=$train_gpu"
echo "watch with: squeue -u \$USER    job logs in logs/slurm/, per-task logs in logs/$DATASET/"
