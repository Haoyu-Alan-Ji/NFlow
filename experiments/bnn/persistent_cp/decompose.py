"""Post-lock population scores on frozen final draws. No training or CP recomputation."""
import argparse

import numpy as np
import torch
from scipy.stats import qmc

from Python.bnn.model import Decoder
from .. import design
from ..fit import LAYOUT, THRESHOLD
from . import base
from .geometry import DGPS, conditional_signal, geometry, write_table

POWER = 14
REPEATS = 8


@torch.inference_mode()
def frozen_mean(decoder, xi, x, mask=None, chunk=512):
    """Keep each draw's continuous gates and all fitted weights, including the intercept."""
    inputs = torch.as_tensor(x, device=xi.device, dtype=xi.dtype)
    keep = None if mask is None else torch.as_tensor(mask, device=xi.device, dtype=xi.dtype)
    return torch.cat([decoder(batch, xi, input_mask=keep).mean(0, dtype=torch.float64)
                      for batch in inputs.split(chunk)]).cpu().numpy()


def sobol_points(seed, power):
    u = qmc.Sobol(design.P, scramble=True, seed=seed).random_base2(power)
    return (2 * u - 1) * design.HALF_WIDTH


def integrate(decoder, xi, selected, dgp, geom, center, scale, sobol_seed,
              power=POWER, repeats=REPEATS):
    """Independent scrambles for the score and for its conditional-mean cross-check."""
    k = int(selected.sum())
    c, b = geom.score(selected), geom.bounds[k]
    f = geom.variance * scale**2
    # Common points within each full/masked difference, new points for E[(f_S-mu_S)^2].
    full, masked, direct = np.empty((3, repeats))
    for r in range(repeats):
        x = sobol_points(sobol_seed + r, power)
        truth = conditional_signal(x, dgp, center, scale, np.ones(design.ACTIVE, dtype=bool))
        mu = frozen_mean(decoder, xi, x)
        mu_s = frozen_mean(decoder, xi, x, selected)
        full[r] = 1 - np.mean((truth - mu)**2) / f
        masked[r] = 1 - np.mean((truth - mu_s)**2) / f

        z = sobol_points(sobol_seed + repeats + r, power)
        f_s = conditional_signal(z, dgp, center, scale, selected)
        mu_s_check = frozen_mean(decoder, xi, z, selected)
        direct[r] = -np.mean((f_s - mu_s_check)**2) / f

    if not np.isfinite([full, masked, direct]).all():
        raise FloatingPointError("Non-finite Sobol score")

    def se(scores):
        return scores.std(ddof=1) / np.sqrt(repeats)

    r2 = masked.mean()
    terms = b - 1, c - b, r2 - c
    return dict(k=k, C=c, B=b, center=center, signal_scale=scale, F=f, snr=f,
                sobol_seed=sobol_seed, points_per_repeat=2**power, repeats=repeats,
                check_seed=sobol_seed + repeats, draws=len(xi),
                r2_full=full.mean(), se_full=se(full), r2_masked=r2, se_masked=se(masked),
                full_minus_masked=(full - masked).mean(), se_full_minus_masked=se(full - masked),
                B_minus_one=terms[0], C_minus_B=terms[1], r2_masked_minus_C=terms[2],
                decomposition_residual=(r2 - 1) - sum(terms),
                direct_third=direct.mean(), se_direct=se(direct),
                orthogonality_residual=terms[2] - direct.mean(),
                se_orthogonality=np.hypot(se(masked), se(direct)), positive_term=int(max(terms) > 0))


def locked_rows():
    spec = base.lock()["selected"]
    for stage, dgp in (("main", "sine"), ("transfer", "product")):
        rows = [row for row in base.records(stage) if all(row[k] == spec[k]
                for k in ("ax", "a1", "a2", "mode"))]
        if sorted(row["seed"] for row in rows) != list(base.FORMAL) or any(
                row["dgp"] != dgp for row in rows):
            raise ValueError(f"Incomplete or duplicated locked fits for {stage}")
        yield from sorted(rows, key=lambda row: row["seed"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    rows = list(locked_rows())
    if args.device == "cuda":
        base.setup()
    decoder = Decoder(LAYOUT, gate_type="smooth_step", gate_scale=1.).to(args.device)
    geometries = {key: geometry(key) for key in DGPS}
    output = []
    for row in rows:
        dgp, seed = row["dgp"], row["seed"]
        result = {k: row[k] for k in ("dgp", "seed", "ax", "a1", "a2", "mode", "status")}
        output.append(result)
        if row["status"] == "failed":
            continue
        with np.load(base.ROOT / row["path"], allow_pickle=False) as archive:
            xi = torch.as_tensor(archive["xi"], device=args.device)
            if xi.shape != (500, LAYOUT.dim):
                raise ValueError("Expected 500 complete final draws")
            active = decoder.events(xi)["active"][:, :design.P]
            pip = active.cpu().numpy().mean(axis=0)
            selected = pip > THRESHOLD
            np.testing.assert_array_equal(archive["pip"], pip)
            np.testing.assert_array_equal(archive["selected"], np.flatnonzero(selected) + 1)
            data = design.generate(seed, DGPS[dgp])
            pred = frozen_mean(decoder, xi, data["X"][data["test_idx"]])
            reload_error = np.max(np.abs(pred - archive["test_pred"]))
            np.testing.assert_allclose(pred, archive["test_pred"], rtol=2e-5, atol=2e-5)
        sobol_seed = 7_000_000 + (dgp == "product") * 1_000_000 + 100 * seed
        result.update(reload_max_abs_diff=reload_error, **integrate(
            decoder, xi, selected, dgp, geometries[dgp], data.get("g_mean", 0.),
            data["signal_scale"], sobol_seed))
        print(dgp, seed, result["k"], result["r2_masked"], result["orthogonality_residual"],
              flush=True)
    write_table("decomposition", output)


if __name__ == "__main__":
    main()
