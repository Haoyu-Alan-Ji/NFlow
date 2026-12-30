#!/bin/bash -l
set -eo pipefail
umask 077
root=$1
role=$2
source "$root/activate.sh"
cd "$root/src"
unset NFLOW_U_CPU NFLOW_RWF_CPU
export PYTHONPATH="$root/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0
if [[ "$(basename "$root")" == rwfcpu_* ]]; then
    export NFLOW_RWF_CPU=1 CUDA_VISIBLE_DEVICES="" MKL_CBWR=AVX2 ATEN_CPU_CAPABILITY=avx2
    export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1
fi
echo "$role $SLURM_JOB_ID $SLURM_ARRAY_TASK_ID $(hostname) $(command -v python)"
if [[ "$role" == pilot || "$role" == worker || "$role" == replay ]]; then
    if [[ "$NFLOW_RWF_CPU" != 1 ]]; then
        nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
    fi
else
    export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
fi
exec python -Bu -m experiments.bnn.rwf_gating.schedule "${@:2}"
