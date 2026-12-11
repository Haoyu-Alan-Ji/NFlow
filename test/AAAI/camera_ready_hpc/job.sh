#!/bin/bash -l
set -eo pipefail
root=$1
kind=$2
setting=$3
cd "$root/snapshot"
source "$root/manifests/activate.sh"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export MPLCONFIGDIR="${TMPDIR:-/tmp}/nflow-mpl-${SLURM_JOB_ID}"
if [[ "$kind" == final ]]; then
    exec python -B -m test.AAAI.camera_ready_hpc.monitor --root "$root" --final
fi
set +e
python -B -m test.AAAI.camera_ready_hpc.worker "$root" "$kind" "$setting"
rc=$?
set -e
if [[ "$rc" == 75 && "$kind" == mh ]]; then
    # A continuation has flushed eight RNG states, iterations and diagnostics.
    scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    exit 0
fi
exit "$rc"
