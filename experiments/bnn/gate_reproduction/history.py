"""Read the two aggregate DSS-LVR references from the pinned Git tree, without checkout."""
from csv import DictReader, DictWriter
from io import StringIO
from math import isclose, isfinite
from pathlib import Path
import subprocess

from test.bnn.reference import REVISION

ROOT = Path(__file__).resolve().parents[3]
SOURCE = "results/bnn/final_mlp_summary.csv"
OUTPUT = ROOT / "results/bnn/gate_reproduction/history.csv"
REGIMES = {"baseline": "sine", "paired_product_0924": "product"}
METRICS = ("r2", "mse", "tpr", "fpr", "accuracy", "dparam", "network_density",
           "path_density", "runtime_sec")


def extract(content):
    """Retain the source's t limits, including endpoints outside [0, 1]."""
    result = {}
    for row in DictReader(StringIO(content)):
        regime = row["regime"]
        if regime not in REGIMES or row["method"] != "DSS-LVR" or row["fit_mode"] != "mlp":
            continue
        if regime in result:
            raise ValueError(f"Duplicate historical reference for {regime}")
        n, p, s = (int(row[k]) for k in ("n", "p", "s"))
        if (n, p, s, float(row["sigma2"])) != (5000, 200, 10, 1.):
            raise ValueError(f"Unexpected design for {regime}")
        out = dict(dgp=REGIMES[regime], regime=regime, revision=REVISION, method=row["method"],
                   n=n, p=p, s=s, sigma2=1., n_total=int(row["n_planned"]),
                   n_valid=int(row["n_success"]), n_failed=int(row["n_failed"]),
                   n_invalid=int(row["n_invalid"]), n_missing=int(row["n_missing"]))
        if (out["n_total"], out["n_valid"], out["n_failed"], out["n_invalid"],
                out["n_missing"], int(row["n_found"])) != (20, 20, 0, 0, 0, 20):
            raise ValueError(f"Incomplete historical cohort for {regime}")
        for metric in METRICS:
            mean, lo, hi = (float(row[metric+k]) for k in ("", "_lo", "_hi"))
            count = int(row[metric+"_n"])
            if count != out["n_valid"] or not all(map(isfinite, (lo, mean, hi))) or not lo <= mean <= hi:
                raise ValueError(f"Unexpected historical summary for {regime}, {metric}")
            out[metric+"_mean"], out[metric+"_lo"], out[metric+"_hi"] = mean, lo, hi
            out[metric+"_n"] = count
        # FP and FN are affine functions of the original per-seed FPR and TPR.
        # Reverse the endpoints for FN. This does not recover any individual seed.
        for key in ("mean", "lo", "hi"):
            out["fp_"+key] = (p-s)*out["fpr_"+key]
            flip = {"mean": "mean", "lo": "hi", "hi": "lo"}[key]
            out["fn_"+key] = s*(1-out["tpr_"+flip])
        out["fp_n"], out["fn_n"] = out["fpr_n"], out["tpr_n"]
        if not isclose(out["accuracy_mean"], 1-(out["fp_mean"]+out["fn_mean"])/p, abs_tol=1e-12):
            raise ValueError(f"Historical support metrics disagree for {regime}")
        result[regime] = out
    if result.keys() != REGIMES.keys():
        raise ValueError("Missing DSS-LVR MLP reference")
    return [result[k] for k in REGIMES]


def main():
    source = subprocess.check_output(["git", "show", f"{REVISION}:{SOURCE}"], cwd=ROOT)
    rows = extract(source.decode("utf-8-sig"))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf8", newline="") as f:
        writer = DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(OUTPUT.relative_to(ROOT), len(rows), "aggregate rows")


if __name__ == "__main__":
    main()
