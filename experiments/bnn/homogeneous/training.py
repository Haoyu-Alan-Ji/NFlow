"""Full-batch DSS-LVR with post-update diagnostics and a fork at epoch 300."""
import json
import random
import time

import numpy as np
import torch

from Python.bnn.metrics import recovery, selection
from Python.bnn.model import Layout
from Python.bnn.train import initialize, _FlowForward
from ..fit import fingerprint, key
from .projection import project


STEPS = (300, 301, 350, 500, 1000, 2000)
BRANCHES = ("normal", "all_on", "true_only")


def intervention(branch, device):
    if branch not in BRANCHES:
        raise ValueError(branch)
    mask = torch.arange(200, device=device) < 10 if branch == "true_only" else None
    return dict(force_all_on=branch != "normal", input_mask=mask)


def get_rng(device):
    state = np.random.get_state()
    return dict(python=random.getstate(), numpy=(state[0], state[1].tolist(), *state[2:]),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def set_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def rng_hash(device):
    rng = torch.get_rng_state() if device.type == "cpu" else torch.cuda.get_rng_state(device)
    return fingerprint(rng.numpy())


def initialize_fit(data, cfg):
    device = torch.device(cfg["runtime"]["device"])
    tr = data["train_idx"]
    X, y = (torch.as_tensor(data[k][tr], device=device) for k in ("X", "y"))
    model = initialize(X, y, Layout(**cfg["layout"]), cfg["fit_seed"], **cfg["model"])
    pair = dict(design_hash=fingerprint(data["X"], data["noise"], tr, data["test_idx"]),
                init_hash=fingerprint(*(p.detach().cpu().numpy() for p in model.parameters())),
                order_hash=fingerprint(model.flow.orderings.cpu().numpy()), rng_hash=rng_hash(device))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    return model, opt, pair


def checkpoint(path, model, opt, cfg, history, elapsed):
    state = dict(config=json.dumps(cfg, sort_keys=True), model=model.state_dict(),
                 optimizer=opt.state_dict(), epoch=STEPS[0], rng=get_rng(model.X.device),
                 history=history.detach().cpu(), seconds=elapsed)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def restore(path, model, opt, cfg):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if key(json.loads(state["config"])) != key(cfg) or state["epoch"] != STEPS[0]:
        raise ValueError("Mismatched warmup checkpoint")
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    if not all(s["step"].item() == STEPS[0] for s in opt.state.values()):
        raise ValueError("Inconsistent Adam state")
    set_rng(state["rng"], model.X.device)
    return state["history"], state["seconds"]


@torch.no_grad()
def structure(decoder, xi, branch):
    """Effective per-draw counts. All-on and fixed masks override latent events."""
    if branch == "normal":
        nodes = decoder.by_layer(decoder.events(xi)["active"])
        counts = torch.stack([x.float().sum(1) for x in nodes], dim=1)
    else:
        widths = (10, 20, 20) if branch == "true_only" else decoder.layout.widths[:-1]
        counts = xi.new_tensor(widths).expand(len(xi), -1)
    closed = (counts == 0)
    return counts.mean(0), closed.float().mean(0), closed.any(1).float().mean()


@torch.no_grad()
def inspect_draws(model, data, test_x, xi, logq, branch):
    """Evaluate in row blocks to limit GPU memory. No score is fed back to training."""
    kw = intervention(branch, model.X.device)
    tr, te = data["train_idx"], data["test_idx"]
    train_parts, sse = [], xi.new_zeros(len(xi))
    for xb, yb in zip(model.X.split(1000), model.y.split(1000)):
        out = model.decoder(xb, xi, **kw)
        sse += (yb - out).square().sum(1)
        train_parts.append(out.mean(0))
    train = torch.cat(train_parts).cpu().numpy()
    test = model.decoder(test_x, xi, **kw).mean(0).cpu().numpy()
    ll = -.5 * (sse/model.sigma2 + len(tr)*torch.log(2*torch.pi*model.sigma2))
    active, closed, empty = structure(model.decoder, xi, branch)
    diag = dict(r2=recovery(data["signal"][te], test)["r2"],
                train_r2=recovery(data["signal"][tr], train)["r2"],
                var=test.var(dtype=float), ll=ll.mean().item(),
                kl=(logq-model.log_prior(xi)).mean().item(), empty=empty.item(),
                active=active.cpu().numpy(), closed=closed.cpu().numpy())
    if any(not np.isfinite(v).all() for v in diag.values()):
        raise FloatingPointError("Nonfinite diagnostic")
    return diag, train, test


@torch.no_grad()
def diagnostic_draws(model, cfg):
    """Common base normals across paired fits and diagnostic epochs only."""
    device = model.X.device
    generator = torch.Generator(device=device).manual_seed(cfg["diagnostic_seed"])
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        if device.type == "cuda":
            torch.cuda.set_rng_state(generator.get_state(), device)
        else:
            torch.set_rng_state(generator.get_state())
        return model.sample_posterior(cfg["train"]["final_draws"])


def score(data, cfg, train, test, xi, decoder, branch):
    tr, te = data["train_idx"], data["test_idx"]
    truth = data["signal"][te]
    stats = dict(pred_train=train, pred_full=test, train_idx=tr, test_idx=te,
                 signal_var=data["signal_var"], pred_sd=test.std(dtype=float))
    stats["near_constant"] = stats["pred_sd"] < cfg["near_constant_sd"]
    for split, idx, pred in (("train", tr, train), ("test", te, test)):
        stats.update({f"{split}_{k}": v for k, v in recovery(data["signal"][idx], pred).items()})
    # Known pairs enter only this supervised benchmark and the descriptive projection.
    products = np.column_stack((np.ones(len(data["X"])), data["T"]))
    beta = np.linalg.lstsq(products[tr], data["y"][tr], rcond=None)[0]
    stats.update(ols_coef=beta, ols_pred=products[te] @ beta,
                 ols_r2=recovery(truth, products[te] @ beta)["r2"])
    stats.update(project(data["L"][te], data["D"][te], truth, test))
    alpha = data["alpha"]
    target = cfg["dgp"]["pair_scale"] * np.sqrt([alpha, 1-alpha])
    stats["target_coef"] = np.tile(target, (5, 1))
    np.testing.assert_allclose(stats["truth_coef"], stats["target_coef"], atol=1e-7, rtol=0)
    error = stats["pred_coef"] - target
    stats.update(coef_error=np.where(target == 0, abs(error), error), coef_abs_error=abs(error))
    if branch == "normal":
        active = decoder.by_layer(decoder.events(xi)["active"])[0]
        pip = active.float().mean(0).cpu().numpy()
        joint = active[:, :10].reshape(len(xi), 5, 2).all(2).float().mean(0).cpu().numpy()
        chosen = pip > cfg["threshold"]
        both = chosen[:10].reshape(5, 2).all(1)
        paths = decoder.paths(xi)
        stats.update(selection(pip, data["feature_true"], cfg["threshold"]))
        stats.update(pip=pip, joint=joint, both=both, n_pairs=both.sum(),
                     exact=bool(both.all() and not chosen[10:].any()),
                     empty_fraction=(paths == 0).float().mean().item(), path_density=paths.mean().item())
    return stats


def fit(data, cfg, path, branch="normal"):
    """Match the original optimizer and draw order. Branches never repeat warmup."""
    model, opt, pair = initialize_fit(data, cfg)
    device = model.X.device
    budget = cfg["train"]
    if budget["warmup"] != STEPS[0] or budget["epochs"] != STEPS[-1]:
        raise ValueError("Budget does not match the diagnostic schedule")
    resume = path.exists()
    if branch != "normal" and not resume:
        raise FileNotFoundError(path)
    history = model.X.new_empty((budget["epochs"], 10))
    test_x = torch.as_tensor(data["X"][data["test_idx"]], device=device)
    model.train()
    start = time.perf_counter()
    transform = None
    if budget["graphs"]:
        base = model.X.new_zeros(budget["train_draws"], model.layout.dim, requires_grad=True)
        transform = torch.cuda.make_graphed_callables(_FlowForward(model.flow), (base,))
    begin, prior_time = 0, 0.
    if resume:
        warm, prior_time = restore(path, model, opt, cfg)
        begin = STEPS[0]
        history[:begin].copy_(warm)
    masks = {b: intervention(b, device) for b in ("all_on", branch)}
    diagnostics = []
    switch_predictions = []
    for epoch in range(max(begin, 1), budget["epochs"]+1):
        if epoch > begin:
            applied = "all_on" if epoch <= STEPS[0] else branch
            opt.zero_grad(set_to_none=True)
            xi, logq = model.sample_posterior(budget["train_draws"], transform)
            ll = model.log_likelihood(xi, **masks[applied])
            prior = model.log_prior(xi)
            objective = (ll + prior - logq).mean()
            (-objective).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), budget["grad_clip"])
            opt.step()
            with torch.no_grad():
                active, closed, empty = structure(model.decoder, xi, applied)
                history[epoch-1] = torch.cat((torch.stack((objective, ll.mean(), (logq-prior).mean())),
                                               active, closed, empty.view(1)))
        if epoch not in STEPS:
            continue
        if not torch.isfinite(history[:epoch]).all():
            raise FloatingPointError(f"Nonfinite training history at or before {epoch}")
        if epoch == STEPS[0]:
            if not resume:
                checkpoint(path, model, opt, cfg, history[:epoch], time.perf_counter()-start)
            pair["warm_rng_hash"] = rng_hash(device)
        with torch.no_grad():
            if epoch == budget["epochs"]:
                model.eval()
                draws, q = model.sample_posterior(budget["final_draws"])
            else:
                before = rng_hash(device)
                draws, q = diagnostic_draws(model, cfg)
                if before != rng_hash(device):
                    raise RuntimeError("Diagnostics advanced the training stream")
            for mode in (("all_on", branch) if epoch == STEPS[0] else (branch,)):
                diag, train_pred, test_pred = inspect_draws(model, data, test_x, draws, q, mode)
                diagnostics.append(diag)
                if epoch == STEPS[0]:
                    switch_predictions.append(test_pred)
    pair["end_rng_hash"] = rng_hash(device)
    stats = score(data, cfg, train_pred, test_pred, draws, model.decoder, branch)
    elapsed = time.perf_counter() - start
    return dict(**stats, **pair, seconds=elapsed, resumed=resume, saved_warm_seconds=prior_time,
                history=history.cpu().numpy(), diag_epoch=np.array((300, *STEPS)),
                diag_mode=np.array(["all_on"] + [branch]*len(STEPS)),
                switch_pred=np.stack(switch_predictions),
                **{"diag_"+k: np.stack([row[k] for row in diagnostics]) for k in diagnostics[0]})
