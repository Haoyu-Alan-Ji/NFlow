"""Original fixed Git runner, separate restored CPU environment, no changes to its optimizer."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from test.bnn.reference import fixed_source, REVISION

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/bnn/gate_reproduction/archive_cpu"


def worker(seed):
    # With fixed_source(), the legacy Python package must be imported before the new one.
    import numpy as np
    import torch
    import scipy
    import sklearn
    import pandas
    import platform

    versions = [platform.python_version(), np.__version__, pandas.__version__, scipy.__version__,
                sklearn.__version__, str(torch.__version__)]
    assert versions == ["3.11.15", "2.0.2", "2.2.3", "1.14.1", "1.5.2", "2.11.0+cpu"]
    assert torch.get_num_threads() == 2 and not torch.cuda.is_available()
    with fixed_source() as p:
        sys.path.insert(0, str(p.parent))
        from Python.bnn import final_mlp_simulator as sim, dss_runner as old
        assert Path(old.__file__).resolve().is_relative_to(p)
        opt = old.cfg
        assert (opt.EPOCHS, opt.WARMUP_EPOCHS, opt.R_TRAIN, opt.R_FINAL) == (2000, 300, 32, 500)
        assert (opt.GATE_TYPE, opt.GATE_SCALE) == ("normalized_requ", 1.)
        path = DATA/f"{seed}.npz"
        if path.exists():
            with np.load(path) as z:
                assert str(z["revision"]) == REVISION and int(z["seed"]) == seed
            return
        DATA.mkdir(parents=True, exist_ok=True)
        config = dict(revision=REVISION, versions=versions, seed=seed, fit_seed=seed+100200,
                      platform=platform.platform(), processor=platform.processor(), cpu_threads=2,
                      dtype="float32", device=str(old._device("auto")), deterministic=torch.are_deterministic_algorithms_enabled(),
                      torch_config=torch.__config__.show(), settings={k: str(v) for k, v in vars(opt).items() if k.isupper()},
                      source_sha256={k: hashlib.sha256((p/k).read_bytes()).hexdigest() for k in
                                     ("bnn/dss_runner.py", "bnn/final_mlp_simulator.py", "model2.py", "bnn_metric.py")})
        archive = sim.save_dataset(p.parent/"case.npz", "baseline", seed)
        with np.load(archive) as d:
            config["design_hash"] = hashlib.sha256(b"".join(d[k].tobytes() for k in
                                                  ("X", "signal", "y", "train_idx", "test_idx"))).hexdigest()
        # The reporting wrapper drops xi. Observe its return before the unmodified caller frees it.
        core = old._fit_vi
        out = {}

        def capture(*args, **kwargs):
            result = core(*args, **kwargs)
            out["xi"] = result[1].detach().cpu().numpy()
            return result

        old._fit_vi = capture
        print("start CPU", seed, time.ctime(), flush=True)
        row = old.run(archive, "mlp", device="auto", with_mcmc=False)
        assert out["xi"].shape == (500, 4703)
        stats = {k: float(row[k]) for k in ("r2", "mse", "tpr", "fpr", "accuracy", "dparam",
                                             "network_density", "path_density", "runtime_sec")}
        with path.with_suffix(".tmp").open("wb") as f:
            np.savez(f, seed=seed, revision=REVISION, config=json.dumps(config), **stats, **out)
        path.with_suffix(".tmp").replace(path)
        print("done CPU", seed, time.ctime(), stats, flush=True)


def launch(seed):
    if (DATA/f"{seed}.npz").exists():
        return
    subprocess.run([sys.executable, "-B", "-X", "utf8", "-u", "-m", __spec__.name,
                    "--one", str(seed)], check=True, cwd=ROOT)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--one", type=int, choices=range(561, 581))
    cli.add_argument("--workers", type=int, default=3)
    options = cli.parse_args()
    if options.one:
        worker(options.one)
    else:
        with ThreadPoolExecutor(max_workers=options.workers) as pool:
            list(pool.map(launch, range(561, 581)))
