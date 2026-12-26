"""Check the complete CUDA baseline, including all poor fits, against unmodified 79070b35."""
import csv
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch

from test.bnn.reference import fixed_source, REVISION

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT/"data/bnn/gate_reproduction"
OUT = ROOT/"results/bnn/gate_reproduction"


def sha(values):
    h = hashlib.sha256()
    for value in values:
        h.update(value.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def stream(net, device):
    # Clone the current RNG state to inspect the next 32 draws without advancing training.
    gen = torch.Generator(device=device)
    gen.set_state(torch.cuda.get_rng_state() if device == "cuda" else torch.get_rng_state())
    eps = torch.randn(32, 4703, device=device, generator=gen)
    return dict(init_hash=sha(net.parameters()), order_hash=sha([net.flow.orderings]),
                loc=sha([net.q0.loc]), scales=sha([net.q0.raw_log_scale]), flow=sha(net.flow.parameters()),
                first_noise=sha([eps]))


def load_row(seed):
    records = []
    for p in (DATA/"main"/str(seed)).glob("*/fit.npz"):
        with np.load(p) as z:
            r = json.loads(str(z["row"]))
            if r["gate_type"] == "normalized_requ":
                records.append((p, r))
    result, = records
    return result


def main(mode):
    device = "cuda" if mode == "cuda" else "cpu"
    if mode == "archive":
        assert torch.__version__ == "2.11.0+cpu" and torch.get_num_threads() == 2
    else:
        assert torch.__version__ == "2.2.2+cu121"
        torch.use_deterministic_algorithms(True)
    with fixed_source() as p:
        sys.path.insert(0, str(p.parent))
        from Python.bnn import dss_runner as old, final_mlp_simulator as sim
        assert Path(old.__file__).resolve().is_relative_to(p)
        original_build = old._build_model
        outputs = []
        signatures = []

        def capture(*args, **kwargs):
            net = original_build(*args, **kwargs)
            signatures.append(stream(net, device))
            return net

        old._build_model = capture
        for seed in range(561, 581):
            path = sim.save_dataset(p.parent/f"case{seed}.npz", "baseline", seed)
            d = old.load_dataset(path, torch.device(device))
            fit_seed = 100200+seed
            random.seed(fit_seed)
            np.random.seed(fit_seed)
            torch.manual_seed(fit_seed)
            if device == "cuda":
                torch.cuda.manual_seed_all(fit_seed)
            info = dict(seed=seed, version=str(torch.__version__), device=device)
            if device != "cuda":
                net = capture(d, (20, 20), "feature_unit_induced_edge", fit_seed)
                info.update(signatures.pop())
                outputs.append(info)
                del net
                continue

            dest, row = load_row(seed)
            ref = DATA/("replay" if seed == 561 else "supplement")/f"sine_{seed}.npz"
            ref.parent.mkdir(exist_ok=True)
            if not ref.exists():
                net, xi, elapsed, _, _ = old._fit_vi(d, "mlp", fit_seed)
                with torch.no_grad():
                    prediction = net.decoder(d["X"][d["te"]], xi).mean(0)
                    pip = net.decoder.feature_semantics(xi)["active"].float().mean(0)
                    density = old.bm.active_path_density(net.decoder, xi)
                tmp = ref.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez(f, revision=REVISION, xi=xi.cpu().numpy(), prediction=prediction.cpu().numpy(),
                             pip=pip.cpu().numpy(), selected=np.flatnonzero(pip.cpu().numpy()>.5)+1,
                             path_density=density, seconds=elapsed, **signatures.pop())
                tmp.replace(ref)
                del net, xi
            else:
                net = capture(d, (20, 20), "feature_unit_induced_edge", fit_seed)
                signatures.pop()
            with np.load(ref) as fixed, np.load(dest) as current:
                assert str(fixed["revision"]) == REVISION
                for key in ("init_hash", "order_hash"):
                    assert str(fixed[key]) == row[key]
                info.update(r2=row["r2"], fp=row["fp"], path_density=row["path_density"],
                            reference_s=float(fixed["seconds"]), paired_s=row["train_s"])
                for k, j in (("xi", "xi"), ("pip", "pip"), ("prediction", "test_pred"), ("selected", "selected")):
                    np.testing.assert_array_equal(fixed[k], current[j])
                    info[k+"_max_abs"] = float(np.max(np.abs(fixed[k]-current[j]), initial=0.))
                info["density_abs"] = abs(float(fixed["path_density"])-row["path_density"])
                assert info["density_abs"] <= 1.e-7
            outputs.append(info)
            print("Verified pinned CUDA", seed, flush=True)
        if mode == "cuda":
            target = OUT/"pinned_sine.csv"
        else:
            target = DATA/f"stream_{mode}.csv"
        with target.open("w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fieldnames=list(outputs[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(outputs)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["local_cpu", "archive", "cuda"])
    main(parser.parse_args().mode)
