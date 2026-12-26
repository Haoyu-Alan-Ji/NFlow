#!/bin/bash -l
# Frozen entry point called by slurm.py. Keep the login node free of persistent processes.
set -eo pipefail
umask 077
root=$1
action=$2
stage=$3
attempt=$4
count=$5
source "$root/activate.sh"
cd "$root/src"
export PYTHONPATH="$root/src:${PYTHONPATH:-}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NFLOW_ATTEMPT="$attempt" CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLBACKEND=Agg MPLCONFIGDIR="${TMPDIR:-/tmp}/nf-finetune-$SLURM_JOB_ID"
printf 'run=%s action=%s stage=%s job=%s shard=%s/%s attempt=%s host=%s python=%s\n' \
       "$root" "$action" "$stage" "$SLURM_JOB_ID" "${SLURM_ARRAY_TASK_ID:-0}" "$count" \
       "$attempt" "$(hostname)" "$(command -v python)"
case "$action" in
  worker) set -- worker "$stage" "${SLURM_ARRAY_TASK_ID:?}" "$count" ;;
  seal) set -- seal "$stage" ;;
  prepare|finish) set -- "$action" ;;
  *) echo "Unknown action" >&2; exit 2 ;;
esac
exec python -B -u -m experiments.bnn.finetune.pipeline --root "$root" "$@"
