#!/bin/bash -l
set -eo pipefail
umask 077
root=$1
stage=$2
source "$root/activate.sh"
cd "$root/src"
export PYTHONPATH="$root/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0
echo "$stage $SLURM_JOB_ID $SLURM_ARRAY_TASK_ID $(hostname) $(command -v python)"
if [[ "$stage" == pilot || "$stage" == worker ]]; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
fi
export MPLBACKEND=Agg MPLCONFIGDIR="${TMPDIR:-/tmp}/nflow-mpl-$SLURM_JOB_ID"
if [[ "$stage" == advance || "$stage" == finish || "$stage" == prepare ]]; then
  exec python -Bu -m experiments.bnn.depth_tuning.schedule "${@:2}"
fi
exec python -Bu -m experiments.bnn.depth_tuning.pipeline "${@:2}"
