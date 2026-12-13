#!/bin/bash -l
set -eo pipefail
cd "$1"
kind="$2"
index="${SLURM_ARRAY_TASK_ID:-0}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR="${TMPDIR:-/tmp}/nflow-formal-$SLURM_JOB_ID"
source "$HOME/NFlow/camera_ready_100C/manifests/activate.sh"
nfpython=$(command -v python)
base=test.AAAI.unified_formal
if [[ "$kind" == prepare ]]; then
    "$nfpython" -B -m "$base.freeze" --check
    "$nfpython" -B -m "$base.cases" --work "$PWD" --archive "$HOME/NFlow/camera_ready_100C"
    exit 0
fi
if [[ "$kind" == summary ]]; then
    ids=$(tail -n +2 monitoring/submissions.csv | cut -d, -f1 | paste -sd, -)
    sacct -X -P -j "$ids" -o JobID,State,ExitCode,Elapsed > monitoring/accounting.psv
    "$nfpython" -B -m "$base.summarize" --work "$PWD" --out "$PWD/results/ratflow/unified_formal"
    exit 0
fi
if [[ "$kind" == vi ]]; then
    settings=(baseline rho025 rho050 rho075 poisson logistic_raw_scale weak_signal low_snr p_gt_n)
    methods=(rat affine semantic_affine_control)
    setting=${settings[index/30]}
    method=${methods[index%3]}
    seed=$((400+(index/3)%10))
    cell="runs/$setting/seed_$seed/$method"
    casefile="cases/$setting/seed_$seed.json"
    "$nfpython" -B -m "$base.vi" --setting "$setting" --method "$method" --seed "$seed" --case "$casefile" --out "$cell"
    "$nfpython" -B -m "$base.score" --setting "$setting" --method "$method" --case "$casefile" --run "$cell"
else
    [[ "$kind" == mh ]]
    settings=(rho025 rho050 rho075 poisson logistic_raw_scale)
    setting=${settings[index/10]}
    seed=$((400+index%10))
    # Use the same MSI R module as the verified historical benchmark.
    # The archived activation script loads MSI's versioned R 4.2.2 module.
    export RSCRIPT=$(command -v Rscript)
    "$RSCRIPT" --vanilla -e 'stopifnot(getRversion() == "4.2.2")'
    "$nfpython" -B -m "$base.mh" --case "cases/$setting/seed_$seed.json" --out "mh/$setting/seed_$seed"
fi
