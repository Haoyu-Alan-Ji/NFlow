"""Run a specified p>n panel locally; matching fitted settings are reused across stages."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import json
from pathlib import Path
import subprocess
import sys
import time

from fit_hd import ROOT, WORK, core, finalize, save

INPUT = ROOT / "data/ratflow/unified_revision/inputs/p_gt_n"
RUNS = WORK / "runs"


def label(depth, temperature, lr, tag):
    temp = int(round(1000*temperature))
    rate = format(Decimal(str(lr))*Decimal(1000000),"f").rstrip("0").rstrip(".")
    # With an integer-valued Decimal ('10') preserve its significant trailing zero.
    if lr*1e6 == int(lr*1e6):
        rate = str(int(lr*1e6))
    base = f"k{depth:02d}_t{temp:03d}_lr{rate.replace('.', 'p')}"
    return base + "_" + tag if tag else base


def run(seed, cfg, out, source):
    out.mkdir(parents=True,exist_ok=True)
    target = out/"config.json"
    cell = {**cfg,"seed":seed}
    if target.exists() and core.read(target)!=cell:
        raise ValueError(f"Different stored config at {out}")
    save(target,cell)
    with (out/"training.log").open("w",encoding="utf-8") as log:
        result = subprocess.run([sys.executable, "-u", str(Path(__file__).with_name("fit_hd.py")),
                                 "--config",str(target),"--inputs",str(source),"--out",str(out)],
                                cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{out}: "+(out/"training.log").read_text(errors="replace")[-1800:])


def main(args):
    prior = core.read(ROOT/"test/AAAI/unified_camera_ready/protocol.json")["settings"]["p_gt_n"]["rat"]
    jobs = []
    for seed in range(400,410):
        for depth in args.depths:
            for tau in args.temperatures:
                for lr in args.lrs:
                    cfg = {**prior,"K":depth,"temperature":tau,"learning_rate":lr}
                    if args.calibration:
                        if not args.tag:
                            raise ValueError("Different calibration requires an explicit label")
                        cfg.update(dict(zip(core.TRANSFORM,args.calibration)))
                    output = RUNS/label(depth,tau,lr,args.tag)/f"seed_{seed}"
                    jobs.append((seed,cfg,output))
    active = {}
    pending = list(jobs)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        while pending or active:
            for future in list(active):
                if future.done():
                    out=active.pop(future)
                    future.result()
                    print("Finished training",out.relative_to(RUNS),flush=True)
            for job in pending[:]:
                seed,cfg,out = job
                case = INPUT/f"seed_{seed}"/"case.json"
                if (out/"fit.json").is_file() or (out/"training_complete.json").is_file():
                    if core.read(out/"config.json")!={**cfg,"seed":seed}:
                        raise ValueError(f"Output configuration conflict at {out}")
                    pending.remove(job)
                    continue
                if len(active)>=args.workers:
                    continue
                provisional = case.with_name("fit_inputs.json")
                source = case if case.is_file() else provisional
                if source.is_file():
                    active[pool.submit(run,seed,cfg,out,source)]=out
                    pending.remove(job)
            # References are prepared in parallel and never enter the optimizer.
            for seed,cfg,out in jobs:
                case = INPUT/f"seed_{seed}"/"case.json"
                if (out not in active.values() and (out/"training_complete.json").is_file()
                        and not (out/"fit.json").exists() and case.is_file()):
                    finalize(out,case.resolve())
            if pending or active:
                time.sleep(5)
    while any(not (out/"fit.json").is_file() for _,_,out in jobs):
        for seed,cfg,out in jobs:
            case = INPUT/f"seed_{seed}"/"case.json"
            if case.is_file() and not (out/"fit.json").exists():
                finalize(out,case.resolve())
        if any(not (out/"fit.json").is_file() for _,_,out in jobs):
            time.sleep(5)
    print(f"All {len(jobs)} fits matched to finalized R ESS references",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--depths",nargs="+",type=int,required=True)
    cli.add_argument("--temperatures",nargs="+",type=float,default=[.075])
    cli.add_argument("--lrs",nargs="+",type=float,default=[5e-6])
    cli.add_argument("--calibration",nargs=4,type=float,metavar=("SLOPE","OFFSET","MEAN","SD"))
    cli.add_argument("--tag",default="")
    cli.add_argument("--workers",type=int,default=6)
    main(cli.parse_args())
