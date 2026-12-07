#!/bin/bash
# Run a whole task list inside one job, WORKERS tasks at a time (scripts/run_task.py --all).
# Used for lists of many short tasks, so they count as one job against per-user submit
# limits.  Account, partition, CPUs and GPUs come from the sbatch command line
# (slurm/submit_cls.sh).  Workers share the job's CPUs evenly (and its GPU, if any).
#
# Near the time limit Slurm sends USR1 and the job is requeued; finished tasks are
# skipped on the rerun and acquisitions resume from their checkpoints.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@300
#SBATCH -o logs/slurm/%x-%j.out

set -uo pipefail
: "${TASKS:?set TASKS to a task list, e.g. --export=ALL,TASKS=tasks/fashion_mnist/train_gpu.txt}"
cd "$SLURM_SUBMIT_DIR"

requeue() {
  echo "[slurm] time limit near: requeueing $SLURM_JOB_ID"
  scontrol requeue "$SLURM_JOB_ID"
}
trap requeue USR1

echo "[slurm] $(date) host=$(hostname) list=${TASKS} workers=${WORKERS:-4} cpus=${SLURM_CPUS_PER_TASK:-?} gpus=${CUDA_VISIBLE_DEVICES:-none}"
uv run --frozen python scripts/run_task.py "$TASKS" --all --workers "${WORKERS:-4}" &
wait $!
status=$?
echo "[slurm] $(date) finished with exit code $status (per-task logs in logs/$(basename "$(dirname "$TASKS")")/$(basename "$TASKS" .txt)/)"
exit $status
