"""Run the original, aligned R ESS chain for a fresh formal dataset."""
import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np

from Python.ratflow import r_bridge
from Python.ratflow.data import Dataset
from .data import SPLIT_SEED, file_digest, read_json, write_json


def timed_r_source(source, dest):
    """Insert wall-clock reads around the unchanged sampler, decoding, and CSV writer."""
    text = source.read_text(encoding="utf-8")
    insertions = {
        "  MC <- ESS.Gibbs(": "  camera_ess_start <- proc.time()[[3]]\n",
        "  write_mcmc_tables(\n": (
            '  cat("sampling,", proc.time()[[3]] - camera_ess_start, "\\n", '
            'file=file.path(job$out_dir, "phase_times.csv"), sep="")\n'
        ),
        "  theta <- t(apply(": "  camera_decode_start <- proc.time()[[3]]\n",
        "  write.csv(\n    pip_tbl,": (
            '  cat("decode_summary,", proc.time()[[3]] - camera_decode_start, "\\n", '
            'file=file.path(out_dir, "phase_times.csv"), append=TRUE, sep="")\n'
            "  camera_write_start <- proc.time()[[3]]\n"
        ),
        "  list(pip = pip_tbl, summary = summary_tbl)": (
            '  cat("serialization,", proc.time()[[3]] - camera_write_start, "\\n", '
            'file=file.path(out_dir, "phase_times.csv"), append=TRUE, sep="")\n'
        ),
    }
    for anchor, insertion in insertions.items():
        if text.count(anchor) != 1:
            raise ValueError(f"Cannot attach reference timer at {anchor!r}")
        text = text.replace(anchor, insertion + anchor)
    with dest.open("x", encoding="utf-8", newline="\n") as f:
        f.write(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    task = read_json(args.task)
    dataset = read_json(args.data.with_name("data.json"))
    data_sha = file_digest(args.data)
    if (task["setting"], int(task["seed"]), data_sha) != (dataset["setting"], dataset["seed"], dataset["data_sha256"]):
        raise ValueError("Reference task and formal data differ")
    with np.load(args.data, allow_pickle=False) as z:
        d = Dataset(z["X"], z["y"], z["beta_true"] if z["beta_true"].size else None,
                    str(z["family"]), dataset["repository_setting"], dataset["seed"], sigma2=float(z["sigma2"]))
        splits = {k: z[k] for k in ("train", "val", "test")}
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    if (out / "_mcmc_original_R").exists():
        raise FileExistsError("Use a new attempt directory for a fresh reference chain")
    original_source = r_bridge.SOURCE
    timed = out / "timed_reference.R"
    timed_r_source(original_source, timed)
    rscript = r_bridge.r_executable(os.environ.get("RSCRIPT", "Rscript"))
    r_bridge.SOURCE = timed
    start = time.perf_counter()
    try:
        ref = r_bridge.reference(d, splits, output=out, rscript=rscript, n_iter=6000,
                                 smax=100, burn=1000, thin=1, beta_eps=.05, split_seed=SPLIT_SEED)
    finally:
        r_bridge.SOURCE = original_source
    bridge_seconds = time.perf_counter() - start
    if ref["beta"].shape != (5000, d.X.shape[1]):
        raise ValueError(f"Unexpected retained reference dimensions: {ref['beta'].shape}")
    rdir = Path(ref["path"])
    with (rdir / "phase_times.csv").open(encoding="utf-8", newline="") as f:
        times = {k: float(v) for k, v in csv.reader(f)}
    actual_source = timed if d.family == "gaussian" else rdir / f"run_original_ESS_{d.family}_likelihood_extension.R"
    write_json(out / "reference.json", dict(
        setting=task["setting"], seed=d.seed, split_seed=SPLIT_SEED, R_seed=d.seed,
        R_rng_note="Original run.R sets the data seed, then make_split resets the RNG to 12345 and calls sample.int before ESS.",
        data_sha256=data_sha, matrix_sha256=dataset["matrix_sha256"], n_iter=6000, burn=1000, thin=1, smax=100,
        retained_draws=5000, beta_eps=.05, coefficient_mapping="V * pmax(W - W0, 0)",
        R_source_sha256=file_digest(original_source), R_timed_source_sha256=file_digest(actual_source),
        command=[rscript, str(actual_source), str(rdir / "manifest.csv"), "1", "6000", "100", "1000", "1", "0.05", str(SPLIT_SEED)],
        reference_dir=rdir.relative_to(out).as_posix(), draw_sha256=file_digest(rdir / "mcmc_beta_draws.csv.gz"),
        reference_generation_s=times["sampling"], reference_process_s=ref["wall_seconds"],
        decode_and_reference_metrics_s=times["decode_summary"], serialization_s=times["serialization"],
        reference_adapter_wall_s=bridge_seconds,
    ))


if __name__ == "__main__":
    main()
