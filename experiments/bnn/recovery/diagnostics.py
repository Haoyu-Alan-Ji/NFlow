"""Fixed-draw diagnostics. No optimization, ranking of starts or training RNG here."""
import math

import numpy as np
import torch

from ..hidden_layers import engine as h
from ..hidden_layers.measure import measure
from . import conditional

EPS_DIRECTION = 1e-5


def split_error(f, y):
    """Use empirical variance denominators. Inputs are (draws, rows), (rows,)."""
    mu = f.mean(0)
    intercept = f.mean(1, keepdim=True)
    b = (mu-y).square().mean()
    v = (f-mu).square().mean()
    vi = (intercept-intercept.mean()).square().mean()
    vs = ((f-intercept)-(mu-mu.mean())).square().mean()
    r = (f-y).square().mean()
    return torch.stack((b, v, vi, vs, r))


def cosine(a, b):
    # A common intercept can dominate float32 near an almost constant function.
    if b is None or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    x, y = a-a.mean(), b-b.mean()
    return float((x @ y)/(np.linalg.norm(x)*np.linalg.norm(y)))


def series(means, y, signal, steps):
    means = np.asarray(means, dtype=np.float64)
    y, signal = np.asarray(y, float), np.asarray(signal, float)
    idx = list(steps).index(40)
    result = []
    for i, mu in enumerate(means):
        sd = np.std(mu) if np.ptp(mu) else 0.
        prior = means[i-1] if i else None
        mse = np.mean((mu-signal)**2)
        result.append(dict(S=sd, level=mu.mean(), weak=sd < EPS_DIRECTION,
                           cos_prev=cosine(mu, prior), cos_40=cosine(mu, means[idx]),
                           corr_y=cosine(mu, y), corr_signal=cosine(mu, signal),
                           signal_mse=mse, signal_r2=1-mse/signal.var()))
    return {k: np.asarray([r[k] for r in result]) for k in result[0]}


def add_directions(rows, data):
    for prefix, ids in (("", data["train"][:100]), ("full_", data["train"]), ("test_", data["test"])):
        metrics = series(rows[prefix+"mu"], data["y"][ids], data["signal"][ids], rows["step"])
        rows.update({prefix+k: v for k,v in metrics.items()})
        rows[prefix+"cos_prev_weak"] = rows[prefix+"weak"] | np.r_[True, rows[prefix+"weak"][:-1]]
        rows[prefix+"cos_40_weak"] = rows[prefix+"weak"] | rows[prefix+"weak"][list(rows["step"]).index(40)]


def evaluation(f, y):
    f, y = f.double(), y.double()
    b, v, vi, vs, r = split_error(f, y).cpu().numpy()
    np.testing.assert_allclose([b+v, vi+vs], [r, v], atol=1e-11, rtol=2e-10)
    return dict(mu=h.as_array(f.mean(0)), B=b, V=v, V_intercept=vi, V_shape=vs, R=r)


def full_hidden(model, xi):
    """Additional representation diagnostics for all 2000 training rows."""
    dec = model.decoder
    gates = dec.by_layer(dec.events(xi)["gate"])
    x = model.X[None]*gates[0][:, None]
    stats = []
    for j in range(2):
        w, b = model.layout.blocks[j]
        a = (torch.bmm(x, dec._weights(xi, j).transpose(1, 2))+xi[:, None, b]).relu_()
        x = a*gates[j+1][:, None]
        stats.append(torch.stack((a.std(1, correction=0).mean(), x.std(1, correction=0).mean(),
                                  a.mean(0).std(0, correction=0).mean(),
                                  x.mean(0).std(0, correction=0).mean(),
                                  (a.amax(1)==0).float().mean())))
    return {"hidden_"+k: v for k, v in zip(("h_sd","gh_sd","h_mean_sd","gh_mean_sd","relu_zero"),
                                            h.as_array(torch.stack(stats).T))}


@torch.no_grad()
def readout(model, data, xi, logq, step, t, shared=None):
    ev = model.decoder.events(xi)
    x, y = model.X, model.y
    f = model.decoder(x, xi)
    ll = -.5*((y[None]-f).square().sum(1)/model.sigma2 + len(y)*torch.log(2*torch.pi*model.sigma2))
    kl = logq-model.log_prior(xi)
    test = data["test"]
    pred = model.decoder(torch.as_tensor(data["X"][test], device=x.device), xi)
    full = evaluation(f, y)
    common = full if len(y)==100 else evaluation(f[:, :100], y[:100])
    hold = evaluation(pred, torch.as_tensor(data["y"][test], device=x.device))
    likelihood, div, objective = h.as_array(torch.stack((ll.mean(),kl.mean(),(ll-kl).mean())))
    expected = -.5*len(y)*(math.log(2*math.pi)+full["R"])
    np.testing.assert_allclose(likelihood, expected, atol=3e-4, rtol=2e-6)
    np.testing.assert_allclose(objective, expected-div, atol=1e-3, rtol=4e-6)
    raw = dict(pred=h.as_array(pred.mean(0)), group_pip=h.as_array(ev["active"].float().mean(0)),
               group_gate=h.as_array(ev["gate"].mean(0)), ll=likelihood, kl=div, elbo=objective)
    row = h.small.assess(data, raw, h.small.opening(model)[0] if step==0 else None)
    if shared is None:
        signal = torch.as_tensor(data["signal"][data["train"][:100]], device=x.device)
        obs = measure(model, xi, x[:100], y[:100], signal)
        np.testing.assert_allclose([obs["B"],obs["V"]],[common["B"],common["V"]],rtol=3e-5,atol=5e-6)
        row.update({k:v for k,v in obs.items() if not k.startswith(("train_", "draw_h", "draw_gh",
                                                                   "draw_relu", "node_"))})
        rep = full_hidden(model, xi) if len(y)>100 else {k:v for k,v in obs.items() if k.startswith("hidden_") and k!="hidden_only"}
        row.update({"full_"+k:v for k,v in rep.items()})
        sd = h.as_array(model.q0.raw_log_scale.clamp(-5.,2.).exp())
        j = model.layout.J
        row.update(q0_weight=np.array([sd[w].mean() for w,_ in model.layout.blocks]),
                   q0_hidden_sd=sd[j+20:j+60].mean(), q0_tau_sd=sd[-1],
                   q0_margin=h.as_array(model.q0.loc[j+20:j+60].mean()-model.q0.loc[-1]),
                   q0_sd=sd.copy(), q0_loc=h.as_array(model.q0.loc).copy())
    else:
        # Forced t=1 changes only the output weight block and its intercept.
        row = {**shared, **row}
        for name, weights in (("w_sd",xi),("w_eff_sd",xi[:, model.layout.blocks[2][0]]*ev["gate"][:,40:])):
            w = model.layout.blocks[2][0]
            raw_w = weights[:,w] if name=="w_sd" else weights
            vals = h.as_array(raw_w.std(0,correction=0))
            row[name] = row[name].copy()
            row[name][-20:] = vals
            for suff,val in (("",np.sqrt(np.mean(vals.astype(float)**2))),("_mean",vals.mean())):
                k = "layer_"+name+suff
                row[k] = row[k].copy()
                row[k][-1] = val
    row.update(common)
    row.update({"full_"+k:v for k,v in full.items()})
    row.update({"test_"+k:v for k,v in hold.items()})
    row.update(step=step,t=t,ll_row=likelihood/len(y),b3_sd=xi[:,model.layout.blocks[-1][1]].std(correction=0).item(),
               elbo_error=objective-(expected-div))
    if not all(np.isfinite(row[k]).all() for k in ("B","V","full_R","r2","kl","ll","elbo","q0_sd")):
        raise FloatingPointError(f"Nonfinite readout at {step}")
    return row


@torch.no_grad()
def pair(model, data, noise, step, cp):
    xi, q = h.sample(model, noise)
    t = conditional.progress(step) if cp else 1.
    effective, logq = conditional.transform(model, xi, q, t)
    actual = readout(model, data, effective, logq, step, t)
    cf = None
    if cp:
        cf = readout(model, data, xi, q, step, 1., actual) if t<1 else actual
    return actual, cf, effective, xi
