"""Matched changes of initial direction, dispersion or margin, never the prior."""
import math
import torch


@torch.no_grad()
def adjust(model,cfg):
    arm=cfg["arm"]
    option=arm["perturb"]
    loc=model.q0.loc
    raw=model.q0.raw_log_scale
    j=model.layout.J
    scale=raw.clamp(-5,2).exp()
    if option=="jitter":
        gen=torch.Generator(device=loc.device).manual_seed(cfg["seed"]+470000+arm["direction"])
        eps=torch.randn(j,generator=gen,device=loc.device,dtype=loc.dtype)
        loc[:j].add_(arm["magnitude"]*scale[:j]*eps)
    elif option=="scale":
        # Preserve the base clamp. If half-SD is below exp(-5), implement the
        # remaining factor in the last affine IAF layer about the same center.
        target=scale[:j]*arm["factor"]
        raw[:j].copy_(target.log().clamp(-5.,2.))
        delta=torch.zeros_like(raw)
        delta[:j]=(target.log()-raw[:j])
        final=model.flow.layers[-1]
        order=final.permutation
        offset=final.conditioner.output.bias
        offset[:len(loc)].copy_((final.scale_clip*torch.atanh(delta/final.scale_clip))[order])
        offset[len(loc):].copy_((loc*(1-delta.exp()))[order])
    elif option=="moment":
        # Per block E||z||² is invariant. Split center energy into variance.
        for parts in model.layout.blocks:
            for s in parts:
                added=.5*loc[s].square().mean()
                raw[s].copy_(.5*(scale[s].square()+added).log())
                loc[s].mul_(math.sqrt(.5))
    elif option=="input" or option=="hidden":
        start,stop=(j,j+200) if option=="input" else (j+200,j+model.layout.G)
        loc[start:stop].add_(arm["shift"])
    else:
        raise ValueError(option)
