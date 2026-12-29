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
if [[ "$(basename "$root")" == ucpu_* ]]; then
  export NFLOW_U_CPU=1 CUDA_VISIBLE_DEVICES="" MKL_CBWR=AVX2 ATEN_CPU_CAPABILITY=avx2
  export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
  export OPENBLAS_NUM_THREADS=1
fi
echo "$stage $SLURM_JOB_ID $SLURM_ARRAY_TASK_ID $(hostname) $(command -v python)"
if [[ "$NFLOW_U_CPU" != 1 && ( "$stage" == pilot || "$stage" == worker ) ]]; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
fi
export MPLBACKEND=Agg MPLCONFIGDIR="${TMPDIR:-/tmp}/nflow-mpl-$SLURM_JOB_ID"
if [[ "$stage" == advance || "$stage" == finish || "$stage" == prepare || "$stage" == handoff ]]; then
  exec python -Bu -m experiments.bnn.u_init.schedule "${@:2}"
fi
exec python -Bu -m experiments.bnn.u_init.pipeline "${@:2}"
