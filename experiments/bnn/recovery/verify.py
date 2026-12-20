"""Read-only verification from saved joint draws (no model fitting or Adam steps)."""
import argparse
import json
import math
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import numpy as np

from ..fit import fingerprint
from ..hidden_layers import engine as h, starts
from ..hidden_layers.verify import training_rng
from . import conditional, protocol as p, rates, training
from .diagnostics import EPS_DIRECTION


equal = np.testing.assert_array_equal
close = np.testing.assert_allclose


def check_directions(fit, prefix, data, rows):
    """Cross-check all 36 directions, including the reads between saved draws."""
    mu = fit[prefix+"mu"]
    def unit(v):
        v = v.astype(float)
        c = v-v.mean(axis=-1, keepdims=True)
        length = np.linalg.norm(c, axis=-1, keepdims=True)
        return c / np.where(np.ptp(v, axis=-1, keepdims=True) > 0., length, np.nan)

    i = p.STEPS.index(40)
    d = unit(mu)
    prev = np.roll(d, 1, axis=0)
    prev[0] = np.nan
    for key, ref in (("cos_prev", prev), ("cos_40", d[i]),
                     ("corr_y", unit(data["y"][rows])), ("corr_signal", unit(data["signal"][rows]))):
        close(fit[prefix+key], (d*ref).sum(-1), atol=1e-12, rtol=1e-12, equal_nan=True)
    sd = np.where(np.ptp(mu, axis=1)>0, mu.std(1), 0.)
    close(fit[prefix+"S"], sd, atol=1e-13)
    close(fit[prefix+"level"], mu.mean(1), atol=1e-13)
    weak = sd < EPS_DIRECTION
    equal(fit[prefix+"weak"], weak)
    equal(fit[prefix+"cos_prev_weak"], weak | np.r_[True, weak[:-1]])
    equal(fit[prefix+"cos_40_weak"], weak | weak[i])
    close(fit[prefix+"R"], fit[prefix+"B"]+fit[prefix+"V"], atol=1e-11, rtol=2e-10)
    close(fit[prefix+"V"], fit[prefix+"V_shape"]+fit[prefix+"V_intercept"], atol=1e-11, rtol=2e-10)


def check_functions(fit, prefix, k, draws, response):
    f = draws.double()
    level = f.mean(1, keepdim=True)
    equal(fit[prefix+"mu"][k], h.as_array(f.mean(0)))
    # Use direct population variance on each axis, independently of split_error.
    parts = torch.stack(((f.mean(0)-response).square().mean(), f.var(0,correction=0).mean(),
                         level.var(correction=0), (f-level).var(0,correction=0).mean(),
                         (f-response).square().mean()))
    keys = ("B", "V", "V_intercept", "V_shape", "R")
    close([fit[prefix+key][k] for key in keys], h.as_array(parts), rtol=2e-10, atol=1e-11)


def check_readout(model, fit, prefix, k, xi, q, test, signal, test_y):
    decoder = model.decoder
    events = decoder.events(xi)
    counts = h.as_array(events["active"].view(500,3,20).sum(2))
    paths = counts.prod(1)
    obs = dict(draw_open=counts, draw_paths=paths, no_path=(paths==0).mean(),
               both=((counts[:,1]==0)&(counts[:,2]==0)).mean(), path_density=paths.mean()/8000,
               group_pip=h.as_array(events["active"].float().mean(0)),
               group_gate=h.as_array(events["gate"].mean(0)))
    if k:
        obs.update(pip=obs["group_pip"][:20], n_selected=(obs["group_pip"][:20]>.5).sum())
    ll = model.log_likelihood(xi)
    kl = q-model.log_prior(xi)
    obs.update(ll=ll.mean().item(), kl=kl.mean().item(), elbo=(ll-kl).mean().item())
    train = decoder(model.X, xi)
    held = decoder(test, xi)
    pred = h.as_array(held.mean(0))
    obs.update(pred=pred)
    for key, actual in obs.items():
        equal(fit[prefix+key][k], actual, err_msg=f"{prefix}{key} at step {p.STEPS[k]}")
    mse = np.mean((pred.astype(float)-signal)**2)
    close([fit[prefix+"mse"][k],fit[prefix+"r2"][k]], [mse,1-mse/signal.var()], atol=1e-12)
    check_functions(fit, prefix, k, train[:, :100], model.y[:100])
    check_functions(fit, prefix+"full_", k, train, model.y)
    check_functions(fit, prefix+"test_", k, held, test_y)


def check_history(case, fit, cfg):
    shape, seed, n = case
    name = p.historical(n, cfg["branch"])
    assert name==cfg["history"]
    if not name:
        assert fit["replay_readouts"]==0
        return 0
    with np.load(h.DATA/shape/str(seed)/name/"fit.npz") as old:
        original = json.loads(str(old["config"]))
        for key in ("init_hash", "order_hash", "train_hash", "model", "train", "train_seed", "diagnostic_seed"):
            assert cfg[key]==original[key], key
        equal(fit["xi"][-1], old["xi"])
        equal(fit["trace"][:, :5], old["trace"][:, 1:6])
        idx = [p.STEPS.index(s) for s in old["step"]]
        assert fit["replay_readouts"]==len(idx)
        for key in ("pred", "pip", "r2", "no_path", "path_density", "ll", "kl", "elbo"):
            equal(fit[key][idx], old[key])
    return 1


def check_trace(fit, n, scheme):
    trace = fit["trace"]
    assert trace.shape==(1000, len(training.NAMES)+len(rates.COLUMNS))
    equal(fit["trace_columns"], training.NAMES+rates.COLUMNS)
    close(training.validate(trace,n), fit["train_elbo_error"], atol=1e-12)
    expected = [rates.multipliers(scheme, i) for i in range(1, 1001)]
    close(trace[:, 10:13], expected, rtol=1e-7)
    assert ((trace[:,4]>=0)&(trace[:,4]<=32)&(trace[:,4]%1==0)).all()


def check_init(model, base, output, fit, eps):
    loc = h.as_array(model.q0.loc)
    sd = h.as_array(model.q0.raw_log_scale.clamp(-5.,2.).exp())
    equal(fit["q0_loc"][0], loc)
    equal(fit["q0_sd"][0], sd)
    allowed = np.zeros(model.layout.dim, dtype=bool)
    allowed[-1] = True
    if output!="original":
        for sl in model.layout.blocks[-1]:
            allowed[sl] = True
            equal(loc[sl], 0.)
            equal(sd[sl], 1.)
    equal(loc[~allowed], h.as_array(base.q0.loc)[~allowed])
    allowed[-1] = False
    equal(sd[~allowed], h.as_array(base.q0.raw_log_scale.exp())[~allowed])
    xi, q = h.sample(model, eps)
    assert torch.equal(xi, model.q0.loc+eps*model.q0.raw_log_scale.exp())
    assert torch.equal(q, model.q0.log_prob(xi))
    return xi, q


@torch.no_grad()
def verify(case, branches):
    shape, seed, n = case
    small, old, cfg0 = h.old_case(shape, seed)
    data = h.read(p.folder(*case)/"data.npz")
    target = small if n==100 else starts.extend(small,seed)
    for key, value in target.items():
        equal(data[key], value, err_msg=key)
    tr, te = data["train"], data["test"]
    base = h.small.start_model(data["X"][tr], data["y"][tr], cfg0)
    eps = torch.randn(500, base.layout.dim, device=base.X.device,
                      generator=h.generator(base, cfg0["diagnostic_seed"]))
    test = torch.as_tensor(data["X"][te], device=base.X.device)
    test_y = torch.as_tensor(data["y"][te], device=base.X.device)
    signal = data["signal"][te].astype(float)
    states = training_rng(cfg0["train_seed"], base.layout.dim)
    assert old["start_rng"]==fingerprint(states[0].numpy())
    assert old["end_rng"]==fingerprint(states[1000].numpy())
    hashes = dict(default_hash=p.model_hash(base), order_hash=fingerprint(h.as_array(base.flow.orderings)),
                  eps_hash=fingerprint(h.as_array(eps)), rng_start=old["start_rng"],
                  train_hash=fingerprint(data["X"][tr], data["y"][tr]))
    assert hashes["default_hash"]==old["init_hash"]
    history = cp_count = 0
    cp_pairs = {}
    for branch in branches:
        path = p.folder(*case)/branch/"fit.npz"
        fit = h.read(path)
        cfg = json.loads(fit["config"])
        assert (cfg["shape"], cfg["seed"], cfg["n"], cfg["branch"])==(*case, branch)
        for key in ("layout", "model", "train", "fit_seed", "train_seed", "diagnostic_seed"):
            assert cfg[key]==cfg0[key], (key,path)
        assert all(cfg[k]==v for k,v in hashes.items()) and fit["end_rng"]==old["end_rng"]
        initial, scheme, output = p.split(branch)
        assert (cfg["initial"], cfg["scheme"], cfg["output"])==(initial,scheme,output)
        cp = output=="CP"
        cp_count += int(cp)
        equal(fit["step"], p.STEPS)
        equal(fit["kept"], p.KEEP)
        equal(fit["t"], [conditional.progress(s) if cp else 1. for s in p.STEPS])
        assert fit["xi"].shape==(4,500,base.layout.dim) and fit["iaf_logq"].shape==(4,500)
        assert ("xi_cf" in fit)==cp and np.isfinite(fit["iaf_logq"]).all()
        history += check_history(case, fit, cfg)
        check_trace(fit, n, scheme)
        model = starts.build(base, initial, cfg0)
        if output!="original":
            conditional.unit_(model)
            cp_pairs.setdefault((initial,scheme), {})[output] = cfg["init_hash"]
        assert cfg["init_hash"]==p.model_hash(model)
        initial_xi, initial_q = check_init(model,base,output,fit,eps)
        for prefix in (("", "cf_") if cp else ("",)):
            for key, rows in (("",tr[:100]), ("full_",tr), ("test_",te)):
                check_directions(fit,prefix+key,data,rows)
            expected = -.5*n*(math.log(2*math.pi)+fit[prefix+"full_R"])-fit[prefix+"kl"]
            close(fit[prefix+"elbo"], expected, atol=1e-3, rtol=4e-6)
        if cp:
            equal(fit["cf_t"], 1.)
            for key in ("pred", "B", "V", "r2", "no_path", "ll", "kl", "elbo"):
                mask = fit["step"]>=120
                equal(fit[key][mask], fit["cf_"+key][mask])
        for j, s in enumerate((0,)+p.KEEP, start=-1):
            k = p.STEPS.index(s)
            raw, q = initial_xi, initial_q
            if s:
                raw = torch.as_tensor(fit["xi_cf" if cp else "xi"][j], device=model.X.device)
                q = torch.as_tensor(fit["iaf_logq"][j], device=model.X.device)
            xi, density = conditional.transform(model, raw, q, float(fit["t"][k]))
            if s:
                equal(h.as_array(xi), fit["xi"][j])
            check_readout(model,fit,"",k,xi,density,test,signal,test_y)
            if cp:
                check_readout(model,fit,"cf_",k,raw,q,test,signal,test_y)
    for pair in cp_pairs.values():
        assert pair["Unit"]==pair["CP"]
    return history,cp_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Only the initial four cases and four branches")
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    cases = p.PILOT_CASES if args.pilot else p.CASES
    branches = p.PILOT if args.pilot else p.BRANCHES
    t0 = h.clock("cuda")
    history = cp_count = 0
    for case in cases:
        old, cp = verify(case,branches)
        history += old
        cp_count += cp
    count = len(cases)*len(branches)
    print(f"Verified {count} fits ({history} matched historical), {4*count} sets of joint draws, "
          f"{4*cp_count} CP counterfactual sets, {count} initial states and {count*len(p.STEPS)} "
          f"direction records in {h.clock('cuda')-t0:.2f}s. "
          f"Peak allocated GPU {torch.cuda.max_memory_allocated()/(2**20):.1f} MiB.")


if __name__=="__main__":
    main()
