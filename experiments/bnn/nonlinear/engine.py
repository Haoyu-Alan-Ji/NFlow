"""One full-batch training loop. Reuse the existing flow, decoder, RNG and Adam fork."""
import json
import time

import numpy as np
import torch

from ..fit import fingerprint
from ..run import save
from ..homogeneous import training as ht
from . import measure


def screen_only(model, columns):
    """External dimension-reduction control, with no oracle input indices."""
    from types import MethodType
    dec=model.decoder
    keep=torch.zeros(model.layout.widths[0],dtype=torch.bool,device=model.X.device)
    keep[columns]=True
    dec.register_buffer("screen_mask",keep,persistent=False)
    forward=dec.forward
    def masked(self,X,xi,force_all_on=False,input_mask=None):
        if not force_all_on or input_mask is not None:
            raise ValueError("Hard-screened controls always use the fixed training mask")
        return forward(X,xi,force_all_on=True,input_mask=self.screen_mask)
    dec.forward=MethodType(masked,dec)


def build(cfg, data):
    arm = cfg["arm"]
    model,opt,pair = ht.initialize_fit(data,cfg)
    if arm.get("layout") and not arm.get("width"):
        # Align role-wise centers to the ordinary two-threshold start. Keep
        # the true prior unchanged. Different dimensions still change the IAF.
        loc=model.q0.loc
        gen=torch.Generator(device=loc.device).manual_seed(cfg["jitter_seed"])
        prefix=model.layout.J+model.layout.G
        common=torch.randn(prefix+2,device=loc.device,dtype=loc.dtype,generator=gen)
        with torch.no_grad():
            loc[:prefix].copy_(cfg["model"]["jitter"]*common[:prefix])
    if arm.get("a",1.)!=1. or arm.get("b",1.)!=1.:
        from Python.bnn.thresholds import configure
        configure(model, a_in=arm["a"], b_in=arm.get("b",1.), coordinate=arm.get("coord","z"))
    if arm.get("block"):
        from .starts import initialize_blocks
        info = initialize_blocks(model,arm["block"],cfg["seed"])
        if arm.get("hard_screen"):
            screen_only(model,info["screen_columns"])
            pair["mask_size"]=len(info["screen_columns"])
        if arm.get("candidate_shift"):
            # q only. No feature is removed and no prior or mask is changed.
            with torch.no_grad():
                j=model.layout.J
                delta=torch.full_like(model.q0.loc[j:j+model.layout.G],arm["candidate_shift"])
                delta[:200].neg_()
                delta[info["screen_columns"]]=arm["candidate_shift"]
                model.q0.loc[j:j+model.layout.G].add_(delta)
        if "column_order" in data:
            order=data["column_order"]
            for k in ("screen_pairs","pairs"):
                if info[k]:
                    info[k]=np.sort(order[np.asarray(info[k])],axis=1).tolist()
            info["screen_columns"]=sorted(order[info["screen_columns"]].tolist())
        pair["start_info"] = json.dumps(info,sort_keys=True)
    if "column_order" in data:
        pair["column_order"]=data["column_order"]
    if arm.get("activation")=="tanh":
        from .activation import use_tanh
        use_tanh(model.decoder)
    if arm.get("perturb"):
        from .perturb import adjust
        adjust(model,cfg)
    if arm.get("restart") and not model.X.is_cuda:
        # On CPU, constructing the network advances the future MC stream.
        ref = dict(cfg,fit_seed=cfg["mc_seed"])
        ht.initialize_fit(data,ref)
    elif arm.get("stream") or arm.get("restart"):
        seed = cfg["mc_seed"]
        if model.X.is_cuda:
            torch.cuda.manual_seed(seed)
        else:
            torch.manual_seed(seed)
    pair.update(init_hash=fingerprint(*(p.detach().cpu().numpy() for p in model.parameters())),
                rng_hash=ht.rng_hash(model.X.device), dim=model.layout.dim,
                n_parameters=sum(p.numel() for p in model.parameters()))
    return model,opt,pair


@torch.no_grad()
def init_stats(model, cfg):
    dev = model.X.device
    with torch.random.fork_rng(devices=[dev] if dev.type=="cuda" else []):
        torch.manual_seed(cfg["diagnostic_seed"])
        z = model.q0.sample(cfg["train"]["final_draws"])
        u = model.flow(z,return_logdet=True)[0]
        return dict(base_mean=z.mean(0).cpu().numpy(), base_var=z.var(0).cpu().numpy(),
                    flow_mean=u.mean(0).cpu().numpy(), flow_var=u.var(0).cpu().numpy(),
                    loc=model.q0.loc.detach().cpu().numpy().copy(),
                    initial_sd=model.q0.raw_log_scale.clamp(-5,2).exp().cpu().numpy())


def run_fit(cfg,data,out, *, replay=None):
    start = time.perf_counter()
    model,opt,details = build(cfg,data)
    dev = model.X.device
    if dev.type=="cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    budget = cfg["train"]
    end, warm = budget["epochs"], budget["warmup"]
    arm = cfg["arm"]
    mode = arm.get("mode","normal")
    check = out/"epoch300.pt" if replay is None else replay[0]
    info = cfg if replay is None else replay[1]
    begin = warm if check.exists() else 0
    details.update(init_stats(model,cfg))
    diag, history = [], model.X.new_empty((end,10))
    grad = model.X.new_full((end,4),torch.nan)
    masks = {b:ht.intervention(b,dev) for b in (mode,"all_on")}

    @torch.no_grad()
    def observe(epoch, modes):
        if epoch==end:
            model.eval()
            xi,q = model.sample_posterior(budget["final_draws"])
        else:
            xi,q = ht.diagnostic_draws(model,cfg)
        for b in modes:
            r,tr,te = measure.readout(model,data,xi,q,b)
            diag.append(dict(epoch=epoch,mode=b,**r))
        if epoch in (300,end) and arm.get("four",False):
            rows = measure.counterfactual(model,data,xi,q)
            details.update({f"cf{epoch}_"+k:v for k,v in rows.items()})
        if epoch==end:
            details.update(measure.evaluate(data,tr,te,model.decoder,xi,mode))
            details.update(draws=xi.cpu().numpy(), logq=q.cpu().numpy())
            if mode=="normal":
                stamp = time.perf_counter()
                details.update(measure.independent_score(model,cfg["elbo_seed"]))
                details["selection_seconds"] = time.perf_counter()-stamp

    first = mode if mode=="true_only" else "all_on"
    observe(0,[first,"normal"] if mode=="normal" else [first])
    model.train()
    transform = None
    if budget["graphs"]:
        base = model.X.new_zeros(budget["train_draws"],model.layout.dim,requires_grad=True)
        transform = torch.cuda.make_graphed_callables(ht._FlowForward(model.flow),(base,))
    if begin:
        hist,elapsed = ht.restore(check,model,opt,info)
        history[:warm].copy_(hist)
        if (out/"warm.npz").exists():
            with np.load(out/"warm.npz") as s:
                grad[:warm].copy_(torch.as_tensor(s["grad"],device=dev))
        details["previous_seconds"] = elapsed
    for i in range(max(begin,1),end+1):
        if i>begin:
            b = first if i<=warm else mode
            opt.zero_grad(set_to_none=True)
            xi,q = model.sample_posterior(budget["train_draws"],transform)
            ll = model.log_likelihood(xi,**masks[b])
            prior = model.log_prior(xi)
            obj = (ll+prior-q).mean()
            (-obj).backward()
            loc = model.q0.loc
            before = loc.detach().clone()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),budget["grad_clip"])
            opt.step()
            with torch.no_grad():
                j = model.layout.J
                grad[i-1] = torch.stack([norm,loc.grad[:j].norm(),loc.grad[j:].norm(),(loc-before).norm()])
                active,closed,empty = ht.structure(model.decoder,xi,b)
                if b=="true_only":
                    active[1:]=xi.new_tensor(model.layout.widths[1:-1])
                if arm.get("hard_screen"):
                    active[0]=details["mask_size"]
                history[i-1] = torch.cat((torch.stack([obj,ll.mean(),(q-prior).mean()]),
                                           active,closed,empty.view(1)))
        if i in (*ht.STEPS,end):
            if not torch.isfinite(history[:i]).all():
                raise FloatingPointError(f"nonfinite at or before {i}")
            if i==warm:
                if not begin:
                    save(out/"warm.npz",grad=grad[:i].cpu().numpy())
                    ht.checkpoint(check,model,opt,cfg,history[:i],time.perf_counter()-start)
                details["warm_rng_hash"]=ht.rng_hash(dev)
            observe(i,[first,mode] if i==warm and first!=mode else [mode])
    if dev.type=="cuda":
        details["peak_bytes"]=torch.cuda.max_memory_allocated(dev)
    return dict(**details, history=history.cpu().numpy(), grad=grad.cpu().numpy(),
                end_rng_hash=ht.rng_hash(dev), resumed=bool(begin),
                seconds=time.perf_counter()-start,
                **{"diag_"+k:np.stack([r[k] for r in diag]) for k in diag[0]})
