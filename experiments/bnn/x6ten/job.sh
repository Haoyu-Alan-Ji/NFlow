#!/bin/bash -l
set -eo pipefail
umask 077
root=$1
role=$2
source "$root/activate.sh"
cd "$root/src"
unset NFLOW_U_CPU NFLOW_RWF_CPU NFLOW_ACT_CPU
export PYTHONPATH="$root/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES="" MKL_CBWR=AVX2 ATEN_CPU_CAPABILITY=avx2
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1
threads=1
if [[ "$role" == pilot || "$role" == worker || "$role" == replay ]]; then
    threads=$SLURM_CPUS_PER_TASK
fi
export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" NUMEXPR_NUM_THREADS="$threads"
echo "$role $SLURM_JOB_ID $SLURM_ARRAY_TASK_ID $(hostname) $(command -v python)"
exec python -Bu -m experiments.bnn.x6ten.schedule "${@:2}"
