"""Coordinate learning rates for the paired recovery fits, after Adam normalization."""
import torch


COLUMNS = ("rate_gate", "rate_scale", "rate_other", "update_gate", "update_scale",
           "update_other_q0", "update_iaf")
SCHEMES = ("base", "global", "gate", "scale", "both", "gradual")


def multipliers(scheme, step):
    """One-based update. The third rate covers the remaining q0 and the whole IAF."""
    if scheme not in SCHEMES or step < 1:
        raise ValueError((scheme, step))
    if scheme == "base" or step > 120:
        return 1., 1., 1.
    if scheme == "global":
        return .25, .25, .25
    if scheme == "gate":
        return .25, 1., 1.
    if scheme == "scale":
        return 1., .25, 1.
    r = .25
    if scheme == "gradual" and step > 40:
        r += .75 * (step-40)/80
    return r, r, 1.


def masks(layout):
    """Disjoint groups on [q0.loc, q0.raw_log_scale], in that order."""
    p = layout.widths[0]
    if (layout.nodes != layout.sources or layout.groups or layout.R != 2
            or layout.r != (1,)*p + (2,)*(layout.G-p)):
        raise ValueError("Need dense node gates with one shared hidden threshold")
    gate = torch.zeros((2, layout.dim), dtype=torch.bool)
    gate[:, layout.J+p:layout.J+layout.G] = True
    gate[:, layout.J+layout.G+1] = True
    scale = torch.zeros_like(gate)
    for w, _ in layout.blocks:
        scale[1, w] = True
    return gate, scale, ~(gate | scale)


class Schedule:
    """Apply one clipped Adam step, returning rates and realized L2 update norms.

    Adam owns the gradients, both moments and step counter. For selected q0
    coordinates we reuse the new moments to apply the smaller step to the old
    parameter. Taking a fraction of a rounded float32 displacement would lose
    precision for small updates. With unit multipliers no coordinates are rewritten.
    """
    def __init__(self, model, scheme):
        self.q0 = (model.q0.loc, model.q0.raw_log_scale)
        self.flow = list(model.flow.parameters())
        self.previous = [torch.empty_like(p) for p in self.flow]
        param = self.q0[0]
        gate, scale, other = masks(model.layout)
        self.groups = torch.stack((gate, scale, other)).to(param)
        self.rates = [multipliers(scheme, s) for s in range(1, 122)]
        self.values = param.new_tensor(self.rates)
        self.slow = []
        if scheme in ("gate", "scale", "both", "gradual"):
            target = gate if scheme == "gate" else scale if scheme == "scale" else gate | scale
            self.slow = [(i, row.to(param.device)) for i, row in enumerate(target) if row.any()]

    @torch.no_grad()
    def step(self, opt, step):
        if step < 1 or len(opt.param_groups) != 1 or opt.param_groups[0]["amsgrad"]:
            raise ValueError("Expected one-based updates and a single standard Adam group")
        k = min(step, 121)-1
        gate, scale, other = self.rates[k]
        group = opt.param_groups[0]
        lr = group["lr"]
        old = torch.stack(self.q0)
        torch._foreach_copy_(self.previous, self.flow)
        if other != 1.:
            group["lr"] = lr * other
            try:
                opt.step()
            finally:
                group["lr"] = lr
        else:
            opt.step()
            rate = min(gate, scale)
            if rate != 1.:
                b1, b2 = group["betas"]
                amount = -lr * rate / (1-b1**step)
                for i, mask in self.slow:
                    p = self.q0[i]
                    state = opt.state[p]
                    denom = state["exp_avg_sq"].sqrt().div_((1-b2**step)**.5).add_(group["eps"])
                    adjusted = torch.addcdiv(old[i], state["exp_avg"], denom, value=amount)
                    p.copy_(torch.where(mask, adjusted, p))

        delta2 = old.sub_(torch.stack(self.q0)).square_()
        q_norms = (self.groups * delta2).sum((1, 2)).sqrt_()
        torch._foreach_sub_(self.previous, self.flow)
        iaf = torch.stack(torch._foreach_norm(self.previous)).norm()
        return torch.cat((self.values[k], q_norms, iaf[None]))
