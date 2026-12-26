"""Numerical sensitivity only. Keep the original integrals, including any sign variation."""
import csv

import numpy as np
import torch

from Python.bnn.model import Decoder
from .. import design
from . import base as b
from .decompose import locked_rows, integrate, POWER, REPEATS
from .geometry import DGPS, geometry, write_table


def main():
    b.setup()
    decoder = Decoder(b.LAYOUT, gate_type="smooth_step").cuda()
    with (b.RESULTS/"decomposition.csv").open(encoding="utf8") as f:
        initial = {(r["dgp"], int(r["seed"])): r for r in csv.DictReader(f)}
    out = []
    for r in locked_rows():
        dgp, seed = r["dgp"], r["seed"]
        raw = initial[dgp, seed]
        if r["status"] != "ok":
            continue
        large = abs(float(raw["orthogonality_residual"])) > 2*float(raw["se_orthogonality"])
        if not (large or r["near_constant"]):
            continue
        with np.load(b.ROOT/r["path"]) as z:
            xi = torch.as_tensor(z["xi"], device="cuda")
            selected = z["pip"] > .5
            level = z["test_pred"].mean()
        d = design.generate(seed, DGPS[dgp])
        center, scale = d.get("g_mean", 0.), d["signal_scale"]
        start = int(raw["sobol_seed"])+40
        high = integrate(decoder, xi, selected, dgp, geometry(dgp), center, scale, start,
                         power=POWER+1, repeats=REPEATS*2)
        row = dict(dgp=dgp, seed=seed, large_residual=int(large), near_constant=r["near_constant"], **high)
        if r["near_constant"]:
            # A constant with value c has score -(c - E[f*])^2/F. Use the DGP's fixed shift.
            event = decoder.events(xi)
            gates = decoder.by_layer(event["gate"])
            strength = torch.stack([g.max(1).values for g in gates], dim=1).prod(1)
            row.update(test_level=level, population_mean=-center*scale,
                       constant_score=-(level+center*scale)**2/high["F"],
                       nonzero_gate_draws=int((strength > 0).sum()),
                       max_product_of_layer_maxima=float(strength.max()))
        print(dgp, seed, high["r2_masked"], high["orthogonality_residual"], flush=True)
        out.append(row)
    if out:
        write_table("precision", out)


if __name__ == "__main__":
    main()
