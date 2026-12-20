"""Run the pilot, then all fixed comparisons. Completed fits are atomic resume points."""
import argparse
import json
import os
import time
import traceback

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import numpy as np

from ..fit import fingerprint
from ..run import save
from ..hidden_layers import engine as h, starts
from . import conditional, diagnostics as d, protocol as p, rates, training

TRACE = training.NAMES+rates.COLUMNS
clock = lambda: h.clock("cuda")


def pack(rows, data):
    values = {k:np.stack([row[k] for row in rows]) for k in rows[0]}
    d.add_directions(values, data)
    return values


def compare(path, cfg, out):
    # These fits are deterministic replays to supply the new dense measurements.
    # Reuse the archived final joint draws once exact identity has been established.
    with np.load(path) as previous:
        orig = json.loads(str(previous["config"]))
        for key in ("layout","train_hash","order_hash","train_seed","diagnostic_seed","init_hash","train","model"):
            assert cfg[key] == orig[key], (key,path)
        np.testing.assert_array_equal(out["trace"][:,:5],previous["trace"][:,1:6])
        idx = [p.STEPS.index(i) for i in previous["step"]]
        for k in ("pred","r2","mse","pip","group_pip","group_gate","no_path","path_density","ll","kl","elbo"):
            np.testing.assert_array_equal(out[k][idx],previous[k],err_msg=f"{path} {k}")
        np.testing.assert_array_equal(out["xi"][-1],previous["xi"])
        out["xi"][-1] = previous["xi"]
        out["replay_readouts"] = len(idx)
        assert str(previous["end_rng"]) == out["end_rng"]


def fit(case, branch, bundle, rt):
    shape, seed, n = case
    data, ref, original, base = bundle
    path = p.folder(*case)/branch/"fit.npz"
    if path.is_file():
        with np.load(path) as f:
            prev = json.loads(str(f["config"]))
            assert (prev["shape"],prev["seed"],prev["n"],prev["branch"]) == (*case,branch)
            if prev["runtime"]["source_sha256"] != rt["source_sha256"]:
                raise RuntimeError(f"Different training source for {path}")
        return False
    start = clock()
    initial, scheme, output = p.split(branch)
    cp = output=="CP"
    model = starts.build(base, initial, original)
    if output != "original":
        conditional.unit_(model)
    model.train()
    init = starts.initial(model)
    cfg = p.cfg_for(branch, base, model, data, original, rt)
    assert cfg["default_hash"]==ref["init_hash"]
    with torch.no_grad():
        z = torch.stack((model.q0.loc, model.q0.loc+model.q0.raw_log_scale.exp()))
        back, ld = model.flow(z,return_logdet=True)
        assert torch.equal(back,z) and torch.count_nonzero(ld)==0
    noise = h.eval_noise(model,cfg)
    cfg["eps_hash"] = fingerprint(h.as_array(noise))
    training.accelerate(model)
    opt = torch.optim.Adam(model.parameters(),lr=cfg["train"]["lr"])
    schedule = rates.Schedule(model,scheme)
    regular = training.Captured(model,False)
    guided = training.Captured(model,True) if cp else None
    torch.manual_seed(cfg["train_seed"])
    cfg["rng_start"] = fingerprint(torch.cuda.get_rng_state().numpy())
    assert cfg["rng_start"] == ref["start_rng"]
    setup = clock()-start
    trace, rows, counter, draws, raw, logqs = [], [], [], [], [], []
    train_s = diagnostic_s = 0.
    last = 0
    for step in p.STEPS:
        if step>last:
            t0 = clock()
            for s in range(last+1,step+1):
                g = guided if cp and s<120 else regular
                if s==1 or (cp and s==120):
                    g.bind()
                stats = g(s)
                update = schedule.step(opt,s)
                trace.append(torch.cat((stats, update)))
            train_s += clock()-t0
        t0 = clock()
        before = torch.cuda.get_rng_state()
        a,cf,xi,u = d.pair(model,data,noise,step,cp)
        rows.append(a)
        if cp:
            counter.append(cf)
        if step in p.KEEP:
            draws.append(h.as_array(xi))
            if cp:
                raw.append(h.as_array(u))
            with torch.no_grad():
                _,q = h.sample(model,noise)
                logqs.append(h.as_array(q))
        assert torch.equal(before,torch.cuda.get_rng_state())
        diagnostic_s += clock()-t0
        last = step
    end_rng = fingerprint(torch.cuda.get_rng_state().numpy())
    assert end_rng==ref["end_rng"]
    matrix = h.as_array(torch.stack(trace))
    err = training.validate(matrix,n)
    out = pack(rows,data)
    if cp:
        alt = pack(counter,data)
        for key in ("pred","B","V","R","elbo","r2","no_path"):
            np.testing.assert_array_equal(out[key][out["step"]>=120],alt[key][out["step"]>=120])
        out.update({"cf_"+k:v for k,v in alt.items()})
        out["xi_cf"] = np.stack(raw)
    out.update(xi=np.stack(draws), iaf_logq=np.stack(logqs), kept=p.KEEP,
               config=json.dumps(cfg,sort_keys=True),trace=matrix,trace_columns=TRACE,
               setup_s=setup,train_s=train_s,diagnostic_s=diagnostic_s,end_rng=end_rng,
               train_elbo_error=err, replay_readouts=0,
               **{"init_"+k:v for k,v in init.items()})
    if cfg["history"]:
        compare(h.DATA/shape/str(seed)/cfg["history"]/"fit.npz",cfg,out)
    save(path,**out)
    print(shape,seed,n,branch,"replay" if cfg["history"] else "new",
          f"train {train_s:.2f}s evaluation {diagnostic_s:.2f}s total {clock()-start:.2f}s",flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("pilot","all","default"))
    parser.add_argument("--shape",choices=p.SHAPES)
    parser.add_argument("--n",type=int,choices=p.NS)
    parser.add_argument("--seed",type=int,choices=p.SEEDS)
    parser.add_argument("--branch",choices=p.BRANCHES)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    rt = p.runtime()
    jobs = p.PILOT_CASES if args.stage=="pilot" else p.CASES
    branches = {"pilot":p.PILOT,"default":("D",),"all":p.BRANCHES}[args.stage]
    count = 0
    for shape,seed,n in jobs:
        if (args.shape and args.shape!=shape) or (args.seed and args.seed!=seed) or (args.n and args.n!=n):
            continue
        case = shape,seed,n
        bundle = p.load_case(*case)
        for branch in branches:
            if args.branch and args.branch!=branch:
                continue
            try:
                count += int(fit(case,branch,bundle,rt))
            except Exception:
                dest = p.folder(*case)/branch
                dest.mkdir(parents=True,exist_ok=True)
                (dest/f"error_{time.time_ns()}.txt").write_text(traceback.format_exc(),encoding="utf8")
                raise
    print("Newly completed runs",count,flush=True)


if __name__=="__main__":
    main()
