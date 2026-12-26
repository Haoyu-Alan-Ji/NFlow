"""Re-score the pinned CPU runner's original draws. Never use these as a GPU pairing arm."""
import argparse
import hashlib
import json
import platform

import numpy as np
import pandas as pd
import torch

from .. import design
from . import archive, tables
from .scoring import score

OUT = archive.ROOT/"results/bnn/gate_reproduction"
FORMAL = tuple(range(561, 581))
PINNED_METRICS = ("r2", "mse", "tpr", "fpr", "accuracy", "dparam", "network_density", "path_density")


def read_fit(seed):
    with np.load(archive.DATA/f"{seed}.npz", allow_pickle=False) as saved:
        cfg = json.loads(str(saved["config"]))
        if cfg["revision"] != archive.REVISION or int(saved["seed"]) != seed or cfg["seed"] != seed:
            raise ValueError("Wrong CPU experiment")
        if (platform.python_version(), np.__version__, str(torch.__version__), torch.get_num_threads()) != (
                cfg["versions"][0], cfg["versions"][1], cfg["versions"][-1], cfg["cpu_threads"]):
            raise RuntimeError("Use the archived CPU environment and its original thread count")
        data = design.generate(seed, "sine")
        digest = hashlib.sha256(b"".join(data[k].tobytes() for k in
                                         ("X", "signal", "y", "train_idx", "test_idx"))).hexdigest()
        if digest != cfg["design_hash"]:
            raise ValueError(f"CPU data mismatch for seed {seed}")
        xi = saved["xi"]
        if xi.shape != (500, tables.LAYOUT.dim):
            raise ValueError(f"Wrong final CPU draw shape {xi.shape}")
        result = score(data, xi, tables.ORIGINAL, 1., device="cpu")
        for metric in PINNED_METRICS:
            np.testing.assert_allclose(result[metric], saved[metric], rtol=1e-10, atol=1e-12,
                                       err_msg=f"CPU {seed}: {metric}")
        key = dict(label=tables.label("sine", tables.ORIGINAL, 1.), stage="archive_cpu",
                   dgp="sine", gate_type=tables.ORIGINAL, gate_scale=1., locked=0, seed=seed, status="ok")
        row = dict(key, source="fixed Git "+archive.REVISION, steps=2000, draws=len(xi), error="",
                   train_s=float(saved["runtime_sec"]), **{k: v for k, v in result.items() if np.isscalar(v)})
        pips = dict(key)
        tables.add_selection(row, pips, result)
        return row, pips


def check():
    fits = tables.read(OUT/"archive_fits.csv")
    if (sorted(fits.seed) != list(FORMAL) or not (fits.stage == "archive_cpu").all()
            or not (fits.gate_type == tables.ORIGINAL).all() or not (fits.gate_scale == 1.).all()
            or not (fits.steps == 2000).all() or not (fits.draws == 500).all()):
        raise ValueError("Unexpected archived CPU cohort")
    pd.testing.assert_frame_equal(tables.summaries(fits), tables.read(OUT/"archive_summary.csv"),
                                  check_dtype=False, atol=1e-12, rtol=1e-12)
    print("Verified archive_summary.csv from archive_fits.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", help="Re-aggregate just the compact CPU table")
    if not p.parse_args().check:
        rows, pips = zip(*(read_fit(seed) for seed in FORMAL))
        fits = pd.DataFrame(rows, columns=tables.FIT_COLUMNS)
        tables.check_pips(fits, pd.DataFrame(pips))
        tables.write(OUT/"archive_fits.csv", fits)
        tables.write(OUT/"archive_summary.csv", tables.summaries(fits))
    check()


if __name__ == "__main__":
    main()
