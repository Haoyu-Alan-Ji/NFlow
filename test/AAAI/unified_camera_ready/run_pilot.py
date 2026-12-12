"""Run the seed-400 cells from the reviewed protocol, each in its own CPU process."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "data/ratflow/unified_camera_ready"


def one(cfg):
    setting, method = cfg["setting"], cfg["method"]
    run = DATA / "runs" / setting / "seed_400" / method
    run.mkdir(parents=True, exist_ok=True)
    cell = {**cfg, "seed":400}
    spec = run/"config.json"
    if spec.exists() and json.loads(spec.read_text(encoding="utf-8")) != cell:
        raise ValueError(f"Output path already has a different config: {run}")
    spec.write_text(json.dumps(cell, indent=2)+"\n", encoding="utf-8")
    if (run/"fit.json").exists():
        if json.loads((run/"fit.json").read_text(encoding="utf-8"))["config"] != cell:
            raise ValueError(f"Different completed fit at {run}")
        return
    with (run/"training.log").open("w", encoding="utf-8") as log:
        result = subprocess.run([sys.executable, "-u", str(HERE/"fit.py"),
                                 "--config", str(spec), "--out", str(run),
                                 "--case", str(DATA/"inputs"/setting/"case.json")],
                                stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{setting}/{method}: see {run/'training.log'}")
    print(f"Finished {setting}/{method}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["rat", "controls"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    settings = json.loads((HERE/"protocol.json").read_text(encoding="utf-8-sig"))["settings"]
    if args.phase == "controls" and ("p_gt_n" not in settings or len(settings) != 9):
        raise ValueError("All nine RAT settings must be frozen before running controls")
    if args.phase == "rat":
        tasks = [rows["rat"] for s, rows in settings.items() if s != "p_gt_n"]
    else:
        tasks = [rows[m] for rows in settings.values() for m in ("affine","semantic_affine_control")]
    assert len(tasks) == (8 if args.phase == "rat" else 18)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(one, tasks))
