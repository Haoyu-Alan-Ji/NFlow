"""Write the Slurm manifests from the approved matrix without running any fit."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

MATRIX = Path("results/ratflow/camera_ready_100C/experiment_matrix.csv")
REAL = {"boston", "gse32448"}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(path, value):
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)

def make_plan(root):
    snapshot = root / "snapshot"
    matrix = snapshot / MATRIX
    with matrix.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    settings = {}
    for row in rows:
        setting, method = row["setting_id"], row["method_id"]
        config = snapshot / row["fit_config_source"]
        if not config.is_file():
            raise FileNotFoundError(config)
        group = settings.setdefault(setting, {"setting": setting, "seeds": [400] if setting in REAL else list(range(400,500)), "rows": {}})
        if method in group["rows"]:
            raise ValueError(f"Repeated matrix row: {setting}/{method}")
        group["rows"][method] = row
    expected = {"baseline","rho025","rho050","rho075","weak_signal","low_snr","p_gt_n","logistic_raw_scale","poisson",*REAL}
    if set(settings) != expected or len(rows) != 28:
        raise ValueError("Unrecognized frozen experiment matrix")
    for s,group in settings.items():
        methods={"rat","mfvb"} | ({"odd_even","thinner"} if s in {"weak_signal","low_snr","p_gt_n"} else set())
        if set(group["rows"]) != methods:
            raise ValueError(f"Unexpected methods for {s}")
    plan={"snapshot":json.loads((snapshot/"SNAPSHOT.json").read_text()), "matrix_sha256":digest(matrix),
          "matrix_md_sha256":digest((snapshot/MATRIX).with_suffix(".md")), "split_seed":12345,
          "settings":list(settings.values()), "mh_seeds":[400],"draws":5000}
    dest=root/"manifests"
    dest.mkdir(exist_ok=True)
    save(dest/"plan.json",plan)
    with (dest/"seeds.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["setting","seed","split_seed","methods","fresh_ESS","independent_MH"])
        for s,g in settings.items():
            for seed in g["seeds"]:
                writer.writerow([s,seed,12345,",".join(g["rows"]),1,int(seed==400)])
    return plan

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    make_plan(parser.parse_args().root.resolve())
