"""One index fits and scores both methods on independently generated cluster data."""
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time
import traceback

import numpy as np
from common import SNAP, load, sha, write

HERE=Path(__file__).resolve().parent
PKG="test.AAAI.camera_ready_hpc."


def fingerprint(design):
    with np.load(design,allow_pickle=False) as z:
        return {k:hashlib.sha256(np.ascontiguousarray(z[k]).tobytes()).hexdigest()
                for k in ("X","y","train","val","test","beta_true")}


def main(index):
    specs=load(HERE/"settings.json")
    if len(specs)!=8 or not 0<=index<80:
        raise ValueError(index)
    setting=list(specs)[index//10]
    seed=400+index%10
    cfg=specs[setting]
    cell=HERE/"runs"/setting/f"seed_{seed}"
    if (cell/"complete.json").is_file():
        return
    cell.mkdir(parents=True,exist_ok=True)
    attempt=cell/f"attempt_{os.environ['SLURM_JOB_ID']}_{time.time_ns()}"
    attempt.mkdir()
    phase_times={}
    def call(phase,argv):
        with (attempt/(phase+".log")).open("w") as f:
            t=time.monotonic()
            timing=attempt/(phase+".resources")
            result=subprocess.run(["/usr/bin/time","-f","%U %S %M","-o",str(timing),sys.executable,
                                   "-B",*map(str,argv)],cwd=SNAP,stdout=f,stderr=subprocess.STDOUT)
            phase_times[phase]={"seconds":time.monotonic()-t,"exit":result.returncode}
            fields=timing.read_text().splitlines()[-1].split()
            if len(fields)==3:
                phase_times[phase]["peak_RSS_KiB"]=int(fields[-1])
            write(attempt/"phase_times.json",phase_times)
            if result.returncode:
                raise RuntimeError(phase+" failed: "+(attempt/(phase+".log")).read_text(errors="replace")[-3500:])
    def module(name,task,out,**inputs):
        args=["-m",PKG+name,"--task",task,"--out",out]
        for k,v in inputs.items():
            args+=["--"+k,v]
        return args
    matrix=SNAP/"results/ratflow/camera_ready_100C/experiment_matrix.csv"
    with matrix.open(encoding="utf-8-sig",newline="") as f:
        rows={r["method_id"]:r for r in csv.DictReader(f) if r["setting_id"]==setting}
    base={"setting":setting,"seed":seed,"split_seed":12345,"matrix_sha256":sha(matrix)}
    mt=attempt/"mfvb_task.json"
    rt=attempt/"rat_task.json"
    task={**base,**cfg["options"],"method":"rat","row":{**rows["rat"],**cfg["row_overrides"]}}
    if cfg.get("template_file"):
        task["row"]["fit_config_source"]=str(HERE/cfg["template_file"])
    write(mt,{**base,"method":"mfvb","row":rows["mfvb"]})
    write(rt,task)
    data=attempt/"data/data.npz"
    ref=attempt/"reference"
    mf=attempt/"mfvb"
    rat=attempt/"rat"
    try:
        call("data",module("data",mt,data.parent))
        call("reference",module("reference",mt,ref,data=data))
        call("fit_mfvb",module("vi",mt,mf,data=data))
        if cfg["adapter"]=="native":
            call("fit_rat",module("vi",rt,rat,data=data))
        elif cfg["adapter"]=="binary":
            call("fit_rat",[HERE/cfg["fit_script"],"--snapshot",SNAP,"--task",rt,"--data",data,"--donor",mf,
                            "--config",HERE/cfg["binary_config"],"--out",rat])
        else:
            if cfg["adapter"]=="stage_donor":
                param=mf/"mfvb.parameters.npz"
                ri=load(ref/"reference.json")
                task["donor"]=dict(setting=setting,seed=seed,method="mfvb",data_sha256=sha(data),
                           parameter_path=str(param),parameter_sha256=sha(param),fit_path=str(mf/"fit.json"),
                           fit_sha256=sha(mf/"fit.json"),reference_sha256=ri["draw_sha256"],
                           mfvb_posterior_sha256=sha(mf/"posterior.npz"))
                write(rt,task)
            call("fit_rat",[HERE/cfg["fit_script"],rt,data,rat])
        records=[]
        inputs=fingerprint(data)
        for method,taskfile,fit in [("mfvb",mt,mf),("rat",rt,rat)]:
            scoring=attempt/(method+"_scores")
            call("score_"+method,module("score",taskfile,scoring,data=data,fit=fit,reference=ref))
            with (scoring/"scores.csv").open(newline="") as f:
                row=next(csv.DictReader(f))
            info=load(fit/"fit.json")
            if (int(row["seed"]),row["setting"],row["method"],int(row["draws"]))!=(seed,setting,method,5000):
                raise ValueError("Invalid score identity")
            row.update({k:info.get(k) for k in ["selected_epoch","generation_seconds","fit_seconds","data_sha256",
                       "source_revision","torch_version","python_version","training_epochs","donor_parameters_sha256"]})
            defs=load(scoring/"score.json")
            row.update({k:defs[k] for k in ["valid_pairs","total_pairs","posterior_sha256","reference_sha256"]})
            if not np.isfinite(float(row["pairwise_SKL"])):
                raise ValueError("Nonfinite Pairwise SKL")
            row.update(hostname=socket.gethostname(),job_id=os.environ["SLURM_JOB_ID"],candidate=cfg["candidate"] if method=="rat" else "Traditional MFVB-DSS",
                       run_directory=str(attempt),fit_path=str(fit),peak_RSS_KiB=phase_times["fit_"+method]["peak_RSS_KiB"],
                       **{k+"_sha256":v for k,v in inputs.items()})
            records.append(row)
        marker=cell/"complete.partial"
        write(marker,records)
        marker.replace(cell/"complete.json")
    except BaseException:
        (attempt/"error.txt").write_text(traceback.format_exc())
        raise

if __name__=="__main__":
    main(int(sys.argv[1]))
