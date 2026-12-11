#!/bin/bash -l
# Run once inside the verified snapshot on the MSI login node.
set -eo pipefail
root=$(cd "$1" && pwd)
cd "$root/snapshot"
mkdir -p "$root"/{manifests,logs,monitoring,summaries}
exec > >(tee -a "$root/logs/deployment.log") 2>&1
trap 'echo "SUBMISSION_ERROR at line $LINENO exit $?" >&2' ERR
activate="$root/manifests/activate.sh"
cat > "$activate" <<'ENV'
module load python3/3.10.9_anaconda2023.03_libmamba
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate nf311
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
ENV
source "$activate"
if ! command -v Rscript >/dev/null || ! command -v R >/dev/null || ! Rscript --vanilla -e 'quit(status=if(getRversion()>="4.1") 0L else 1L)'; then
    # Sites may expose R only as a versioned module.
    rmod=$(module -t avail 2>&1 | sed -E 's/\([^)]*\)//g;s/^[[:space:]]+//' | grep -E '^[Rr]/[0-9]' | sort -V | tail -1 || true)
    if [[ -z "$rmod" ]]; then rmod=R; fi
    module load "$rmod"
    printf 'module load %q\n' "$rmod" >> "$activate"
fi
for cmd in sbatch squeue sacct scontrol R Rscript python; do command -v "$cmd"; done
test -x /usr/bin/time
if ! Rscript --vanilla -e 'quit(status=if(requireNamespace("posterior",quietly=TRUE)) 0L else 1L)'; then
    mkdir -p "$root/rlibs"
    export R_LIBS="$root/rlibs:${R_LIBS:-}"
    printf 'export R_LIBS=%q:"${R_LIBS:-}"\n' "$root/rlibs" >> "$activate"
    Rscript --vanilla -e 'options(timeout=90); src<-commandArgs(TRUE)[1]; if (file.exists(file.path(src,"src/contrib/PACKAGES"))) {options(repos=c(local=paste0("file://",src)))} else {options(repos=c(CRAN="https://cloud.r-project.org"))}; install.packages("posterior",lib=.libPaths()[1],Ncpus=1); stopifnot(requireNamespace("posterior",quietly=TRUE))' "$root/snapshot/vendor"
fi
Rscript --vanilla -e 'stopifnot(requireNamespace("posterior",quietly=TRUE)); print(packageVersion("posterior"))'
{
    date -u; hostname; uname -a; lscpu; module list 2>&1; command -v python; python -VV
    python -m pip list --format=freeze; Rscript --vanilla -e 'sessionInfo(); packageVersion("posterior")'
    R CMD config CXX; scontrol show config | grep -E 'ClusterName|MaxArraySize|AccountingStorageType'
    df -hP "$root"; quota -s 2>/dev/null || true
} > "$root/manifests/environment.txt"
# Resolve Python, R, and compiled MH dependencies without taking scientific draws.
python -B - <<'PY'
import ast, importlib
from pathlib import Path
import torch,numpy,pandas,scipy,matplotlib,sklearn,threadpoolctl
for p in Path("test/AAAI/camera_ready_hpc").glob("*.py"):
    ast.parse(p.read_text(encoding="utf8"),str(p))
    importlib.import_module("test.AAAI.camera_ready_hpc."+p.stem)
PY
Rscript --vanilla -e 'invisible(lapply(commandArgs(TRUE), parse))' test/AAAI/run.R test/AAAI/camera_ready_hpc/mh_chain.R data/ratflow/camera_ready_preflight_seed400/diagnostics/posterior.R
mkdir -p "$root/manifests/kernel_check"
cp test/AAAI/camera_ready_hpc/mh_kernel.cpp "$root/manifests/kernel_check/"
(cd "$root/manifests/kernel_check" && R CMD SHLIB mh_kernel.cpp > build.log 2>&1 && Rscript --vanilla -e 'dyn.load("mh_kernel.so"); stopifnot(is.loaded("run_segment"))')
python -B -m test.AAAI.camera_ready_hpc.plan --root "$root"
if [[ -s NOTIFY_EMAIL ]]; then cp NOTIFY_EMAIL "$root/manifests/notify_email.txt"; fi
python -B -m test.AAAI.camera_ready_hpc.submit --root "$root"
nohup python -B -m test.AAAI.camera_ready_hpc.monitor --root "$root" </dev/null >"$root/monitoring/monitor.log" 2>&1 &
monitor_pid=$!
echo "$monitor_pid $(hostname)" > "$root/monitoring/monitor.pid"
disown "$monitor_pid" || true
for _ in $(seq 1 30); do
    if [[ -s "$root/monitoring/progress.csv" ]]; then break; fi
    kill -0 "$monitor_pid" || { cat "$root/monitoring/monitor.log"; exit 3; }
    sleep 2
done
test -s "$root/monitoring/progress.csv" || { tail -30 "$root/monitoring/monitor.log"; exit 4; }
echo "MONITOR_ACTIVE $monitor_pid $(hostname) $root/monitoring"
cat "$root/monitoring/progress.csv"
echo "HANDOFF $root"
