"""Locked, function-only start for the fresh cases. No structure search or B3 cost."""
from . import common as c, starts
from ..hidden_layers import engine as h

COMPARISONS = {key:(source,"B2" if b else None,mode)
               for key,(source,b,mode) in c.COMPARISONS.items()}


def prepare(x,y,seed,teacher,device="cuda"):
    clock = lambda: h.clock(device)
    begin = clock()
    rng = starts.streams(seed)
    model = starts.m50(x,y,seed,device)
    loc = h.as_array(model.q0.loc).copy()
    out = dict(B0=loc, B2=loc.copy(), fallback=bool(teacher.constant), nodes=0,
               setup_s=clock()-begin, structure_s=0.,B2_s=0.)
    if not out["fallback"]:
        t = clock()
        out["B2"],out["B2_loss"] = starts._function(model,loc,teacher,rng)
        out["B2_s"] = clock()-t
    t = clock()
    starts._check(model,teacher,rng,out,("B0","B2"))
    out["check_s"] = clock()-t
    return out
