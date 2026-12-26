"""Compare both formal DGPs with the pinned historical simulators, without fitting."""
import argparse
import csv
import hashlib
from pathlib import Path
import platform
import sys

import numpy as np
import torch

from test.bnn.reference import fixed_source, REVISION
from .. import design


OUT = Path(__file__).resolve().parents[3] / "results/bnn/gate_reproduction"
REGIMES = (("baseline", "sine", "sine"), ("paired_product_0924", 1., "product"))


def compare(sim, regime, t, dgp, seed):
    x, y, truth, f, info, tr, ev, te = sim.simulate(regime, seed)
    current = design.generate(seed, t)
    if (x.shape != (5000, 200) or len(tr) != 4000 or len(te) != 1000 or len(ev)
            or info["split_seed"] != seed+123456 or info["sigma2"] != 1.):
        raise ValueError("Unexpected historical design")
    # The historical simulator stores y and f. Replay its pre-rounding noise
    # stream independently, check the stored response, then compare both noises.
    if regime == "baseline":
        g = torch.Generator(device="cpu").manual_seed(seed)
        torch.rand(x.shape, dtype=x.dtype, generator=g)
        raw = torch.randn(len(x), dtype=x.dtype, generator=g).numpy()
    else:
        raw = np.random.default_rng(seed+777777).normal(size=len(x))
    np.testing.assert_array_equal((f.numpy()+raw).astype(np.float32), y.numpy())
    old = dict(X=x.numpy(), signal=f.numpy(), y=y.numpy(), noise=raw, feature_true=truth.numpy(),
               train_idx=tr, test_idx=te)
    row = dict(dgp=dgp, seed=seed, n_train=len(tr), n_test=len(te))
    h = hashlib.sha256()
    for name, value in old.items():
        new = current[name]
        np.testing.assert_array_equal(value, new, err_msg=f"{dgp} {seed} {name}")
        row[name+"_max_abs"] = float(np.abs(value-new).max())
        # NumPy 1.x and 2.x may choose different permutation integer widths on Windows.
        canonical = value.astype("<i8") if name in ("train_idx", "test_idx") else value
        h.update(np.ascontiguousarray(canonical).tobytes())
    row.update(data_sha256=h.hexdigest(), revision=REVISION, python=platform.python_version(),
               torch=str(torch.__version__), numpy=np.__version__, threads=torch.get_num_threads())
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", choices=("archive", "local"), required=True,
                        help="runtime label for the comparison table")
    args = parser.parse_args()
    if args.tag == "archive":
        if (platform.python_version(), np.__version__, str(torch.__version__)) != (
                "3.11.15", "2.0.2", "2.11.0+cpu"):
            raise ValueError("archive requires the archived software versions")
    rows = []
    with fixed_source() as source:
        sys.path.insert(0, str(source))
        try:
            from bnn import final_mlp_simulator as sim
            if Path(sim.__file__).resolve() != source/"bnn"/"final_mlp_simulator.py":
                raise RuntimeError("Did not import the isolated historical simulator")
            if list(sim.fcfg.SEEDS) != list(range(561, 581)):
                raise ValueError("Unexpected historical data seeds")
            for regime, t, dgp in REGIMES:
                for seed in sim.fcfg.SEEDS:
                    rows.append(compare(sim, regime, t, dgp, seed))
        finally:
            sys.path.pop(0)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"design_{args.tag}.csv"
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(path.name, len(rows), "paired datasets matched. PyTorch", torch.__version__,
          "NumPy", np.__version__, "CPU threads", torch.get_num_threads())


if __name__ == "__main__":
    main()
