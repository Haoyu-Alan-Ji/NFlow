"""Measurements use the original unprojected prediction. No test-set selection."""
import math
import numpy as np
import torch

from Python.bnn.metrics import selection, recovery
from ..homogeneous import training as ht
from . import shapes


def projections(data, test):
    rows = data["test_idx"]
    Z = [np.ones(len(rows)), data["L"][rows], data["D"][rows]]
    spec = shapes.spec(data["name"])
    a, m = spec["alpha"], spec["m"]
    l, d = np.sqrt(a), spec["eta"] * np.sqrt(1-a-m)
    coeffs = [np.repeat(l, 5), np.repeat(d, 5)]
    if m:
        Z.append(data["U"][rows])
        coeffs.append(np.repeat(np.sqrt(m/2), 10))
    target = spec["pair_scale"] * np.concatenate(coeffs)
    design = np.column_stack(Z)
    y = np.column_stack([data["signal"][rows], test])
    beta, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    assert rank == design.shape[1]
    np.testing.assert_allclose(beta[1:, 0], target, atol=1e-7, rtol=0)
    err = beta[1:, 1] - target
    out = dict(projected_coef=beta, target=target, coef_abs_error=abs(err),
               coef_error=np.where(target == 0, abs(err), err),
               outside=np.mean((test - design @ beta[:, 1])**2),
               noisy_mse=np.mean((data["y"][rows].astype(float)-test)**2))
    for i, kind in enumerate(("L","D","U")[:len(coeffs)]):
        sl = slice(5*i, 5*i+len(coeffs[i]))
        out.update({kind+"_pred": beta[1:, 1][sl].mean(), kind+"_true": target[sl][0],
                    kind+"_mae": abs(err[sl]).mean()})
    return out


def evaluate(data, train, test, decoder, xi, mode):
    tr, te = data["train_idx"], data["test_idx"]
    stats = dict(pred_full=test, pred_train=train, train_idx=tr, test_idx=te,
                 pred_sd=test.std(dtype=float), near_constant=test.std(dtype=float)<1e-4,
                 **projections(data, test))
    for name, ix, pred in (("train",tr,train), ("test",te,test)):
        stats.update({name+"_"+k:v for k,v in recovery(data["signal"][ix],pred).items()})
    X = np.column_stack((np.ones(len(data["X"])),data["T"]))
    fit = np.linalg.lstsq(X[tr],data["y"][tr],rcond=None)[0]
    stats["ols_r2"] = recovery(data["signal"][te], X[te]@fit)["r2"]
    if mode == "normal":
        on = decoder.events(xi)["active"][:, :200]
        if "restore_columns" in data:
            on = on[:,data["restore_columns"]]
        pip = on.float().mean(0).cpu().numpy()
        chosen = pip>.5
        both = chosen[:10].reshape(5,2).all(1)
        stats.update(selection(pip, data["feature_true"]))
        stats.update(pip=pip, n_pairs=both.sum(), both=both,
                     joint=on[:,:10].reshape(-1,5,2).all(2).float().mean(0).cpu().numpy(),
                     exact=bool(both.all() and not chosen[10:].any()))
    return stats


@torch.no_grad()
def readout(model, data, xi, q, mode):
    dev = xi.device
    X = torch.as_tensor(data["X"][data["test_idx"]], device=dev)
    r, train, test = ht.inspect_draws(model, data, X, xi, q, mode)
    dec = model.decoder
    ev = dec.events(xi)
    layers = dec.by_layer(ev["gate"])
    if mode != "normal":
        layers = [torch.ones_like(g) for g in layers]
        if mode=="true_only":
            layers[0][:,10:] = 0
            r["active"][1:]=dec.layout.widths[1:-1]
        if hasattr(dec,"screen_mask"):
            layers[0][:,~dec.screen_mask] = 0
            r["active"][0]=int(dec.screen_mask.sum().item())
    density = math.prod((g>0).float().mean(1) for g in layers)
    r.update(gate=np.array([[g.mean().item(),g.square().mean().item()] for g in layers]),
             margin=np.array([[g.mean().item(),g.std().item()] for g in dec.by_layer(ev["margin"])]),
             path_density=density.mean().item())
    # Across examples and posterior draws, independently of selection metrics.
    pred = dec(X,xi,**ht.intervention(mode,dev))
    v = pred.var(0,unbiased=False).mean()
    mse = (pred.mean(0)-torch.as_tensor(data["y"][data["test_idx"]],device=dev)).square().mean()
    r.update(draw_var=v.item(), mean_mse=mse.item(), expected_mse=(mse+v).item(),
             within_var=pred.var(1,unbiased=False).mean().item())
    # Layer diagnostics on a fixed training prefix only.
    h = model.X[:128][None].expand(len(xi),-1,-1)
    layer = []
    for i, (_,b) in enumerate(model.layout.blocks[:-1]):
        pre = (h*layers[i][:,None,:]) @ dec._weights(xi,i).transpose(1,2) + xi[:,None,b]
        h = torch.tanh(pre) if getattr(dec,"activation","relu")=="tanh" else torch.relu(pre)
        dead = h.abs()>.99 if getattr(dec,"activation","relu")=="tanh" else h==0
        layer.append([pre.mean(),pre.std(),h.std(),dead.float().mean(),dead.all(1).float().mean()])
    r["layer"] = torch.stack([torch.stack(a) for a in layer]).cpu().numpy()
    return r,train,test


@torch.no_grad()
def counterfactual(model, data, xi, q):
    """Change only the applied multipliers. Same weights, draws and margins."""
    dec = model.decoder
    orig = dec.events
    rows = []
    try:
        for mode in ("all_on","input","hidden","normal"):
            def events(z):
                ev = orig(z)
                gate = ev["gate"].clone()
                if mode in ("all_on","hidden"):
                    gate[:,:200] = 1.
                if mode in ("all_on","input"):
                    gate[:,200:] = 1.
                return dict(ev,gate=gate,active=gate>0)
            dec.events = events
            rows.append(readout(model,data,xi,q,"normal")[0])
    finally:
        dec.events = orig
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}


@torch.no_grad()
def independent_score(model, seed, n=512):
    """New stream, no testing inputs, no truth. MCSE treats one draw as one unit."""
    device = model.X.device
    with torch.random.fork_rng(devices=[device] if device.type=="cuda" else []):
        torch.manual_seed(seed)
        elbo = []
        for _ in range(n//32):
            x,q = model.sample_posterior(32)
            elbo.append(model.log_likelihood(x)+model.log_prior(x)-q)
        scores = torch.cat(elbo).double().cpu().numpy()
    return dict(elbo_samples=scores, train_elbo=scores.mean(),
                elbo_se=scores.std(ddof=1)/np.sqrt(len(scores)))
