#!/bin/bash
# One task of a task list per array element (see scripts/cls_tasks.py, scripts/run_task.py).
# Account, partition, GPUs and the array range come from the sbatch command line
# (slurm/submit_cls.sh), so this script serves every partition.
#
# Near the time limit Slurm sends USR1; the task is then requeued and resumes from
# its last acquisition checkpoint (finished runs are skipped).
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@300
#SBATCH -o logs/slurm/%x-%A_%a.out

set -euo pipefail
: "${TASKS:?set TASKS to a task list, e.g. --export=ALL,TASKS=tasks/fashion_mnist/acquire_gpu.txt}"
cd "$SLURM_SUBMIT_DIR"

requeue() {
  echo "[slurm] time limit near: requeueing ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
  scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
}
trap requeue USR1

echo "[slurm] $(date) host=$(hostname) task=${SLURM_ARRAY_TASK_ID} list=${TASKS} gpus=${CUDA_VISIBLE_DEVICES:-none}"
uv run --frozen python scripts/run_task.py "$TASKS" "$SLURM_ARRAY_TASK_ID" &
wait $!
