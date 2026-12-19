"""Run A1, A2, A3 in sequence. B requires the written observations and locked choices."""
import argparse
import json
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import numpy as np

from ..run import ROOT, read, save
from ..fit import fingerprint
from . import engine as e, design, donors

DATA = ROOT / "data/bnn/small_n"
RESULTS = ROOT / "results/bnn/small_n"
FIGURES = ROOT / "figures/bnn/small_n"


def folder(stage, shape, seed):
    return DATA / stage / shape / str(seed)


def sample(stage, shape, seed):
    path = folder(stage, shape, seed)/"data.npz"
    data = design.generate(stage, shape, seed)
    if stage == "A3":
        previous = read(folder("A2", shape, seed)/"data.npz")
        np.testing.assert_array_equal(data["X"][:, :20], previous["X"])
        for key in ("train", "test", "y", "signal", "noise", "groups", "active", "parts"):
            np.testing.assert_array_equal(data[key], previous[key])
    if not path.exists():
        save(path, **data)
    stored = read(path)
    for name in data:
        np.testing.assert_array_equal(data[name], stored[name])
    return stored


def screen(method, x, y, cfg, dest):
    if method == "Default":
        return None, 0.
    path = dest/"score.npz"
    if method == "Nonparametric":
        run, seed = donors.nonparametric, cfg["screen_seed"]
    else:
        run, seed = donors.traditional, cfg["mfvb_seed"]
    train_hash = fingerprint(x, y)
    source = cfg["runtime"]["source_sha256"]["experiments/bnn/small_n/donors.py"]
    if path.exists():
        old = read(path)
        if (old["train_hash"], old["source"], old["seed"]) != (train_hash, source, seed):
            raise ValueError(f"Incompatible preliminary fit {path}")
        return old["score"], old["seconds"]
    device = cfg["runtime"]["device"]
    start = e.clock(device)
    scores = run(x, y, seed)
    seconds = e.clock(device)-start
    save(path, **scores, seconds=seconds, train_hash=train_hash, source=source)
    return scores["score"], seconds


def one(stage, shape, seed, info, middle=False):
    cfg = e.settings(stage, shape, seed, info)
    data = sample(stage, shape, seed)
    tr = data["train"]
    x, y = data["X"][tr], data["y"][tr]
    cfg["train_hash"] = fingerprint(x, y)
    base = None
    pairing = set()
    for method in (e.METHODS if stage == "B" else ("Default",)):
        dest = folder(stage, shape, seed)/method
        path = dest/"fit.npz"
        signature = json.dumps(dict(cfg, method=method), sort_keys=True)
        if path.exists():
            record = read(path, skip=("xi", "trace"))
            if record["config"] != signature:
                raise ValueError(f"Existing fit has a different configuration: {path}")
        else:
            device = info["device"]
            if base is None:
                start = e.clock(device)
                base = e.start_model(x, y, cfg)
                build_s = e.clock(device)-start
            score, donor_s = screen(method, x, y, cfg, dest)
            model, init = e.clone_start(base, score, cfg)
            record, opt = e.train(model, data, cfg)
            setup_s = build_s+init["copy_s"]
            total = setup_s+donor_s+init["transfer_s"]+record["train_s"]+record["readout_s"]
            record.update(**init, config=signature, setup_s=setup_s, donor_s=donor_s, total_s=total,
                          base_hash=fingerprint(*(v.detach().cpu().numpy() for v in base.parameters())))
            dest.mkdir(exist_ok=True, parents=True)
            # fit.npz marks a complete fit, including its recoverable final state.
            state = dest/"epoch1000.pt"
            tmp = state.with_suffix(".tmp")
            model.save(tmp)
            if middle and method == "Default":
                payload = torch.load(tmp, map_location="cpu", weights_only=True)
                payload.update(opt=opt.state_dict(), rng=torch.cuda.get_rng_state(), config=signature)
                torch.save(payload, tmp)
            tmp.replace(state)
            save(path, **record)
            del opt, model
            print(f"{stage} {shape} {seed} {method} R2={record['r2'][-1]:.4f} "
                  f"n={record['n_selected'][-1]} {total:.2f}s", flush=True)
        pairing.add((record["base_hash"], record["start_rng"], record["end_rng"]))
    if len(pairing) != 1:
        raise AssertionError("Unpaired start or training stream")


def selected():
    med = {}
    for shape in design.SHAPES["A2"]:
        scores = [read(folder("A2", shape, seed)/"Default/fit.npz", skip=("xi",))["r2"][-1]
                  for seed in e.SEEDS_A]
        med[shape] = float(np.median(scores))
    order = sorted(med, key=med.get, reverse=True)
    high, low = order[0], order[-1]
    center = float(np.median(list(med.values())))
    dist = {s: abs(v-center) for s, v in med.items() if s not in (high, low)}
    middle = next(k for k in dist if np.isclose(dist[k], min(dist.values()), rtol=0, atol=1e-14))
    return dict(high=high, middle=middle, low=low, center=center, medians=med)


def choices():
    note, lock = RESULTS/"A_observations.md", RESULTS/"B_selection.json"
    plan = selected()
    if not note.exists() or not lock.exists() or json.loads(lock.read_text(encoding="utf8")) != plan:
        raise RuntimeError("Record A observations and the A2 median choices before generating B")
    return [plan[k] for k in ("high", "middle", "low")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("A", "A1", "A2", "A3", "select", "B", "time"))
    stage = parser.parse_args().stage
    if stage == "select":
        plan = selected()
        print(json.dumps(plan, indent=2))
        RESULTS.mkdir(parents=True, exist_ok=True)
        path = RESULTS/"B_selection.json"
        if not path.exists():
            path.write_text(json.dumps(plan, indent=2)+"\n", encoding="utf8")
        elif json.loads(path.read_text(encoding="utf8")) != plan:
            raise ValueError("Existing A2 ranking differs")
        return
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    info = e.runtime("cuda")
    if stage == "time":
        from .budget import compare
        for seed in e.SEEDS_B:
            compare(choices()[1], seed)
        return
    for block in (("A1", "A2", "A3") if stage == "A" else (stage,)):
        shapes = choices() if block == "B" else design.SHAPES[block]
        for shape in shapes:
            for seed in (e.SEEDS_B if block == "B" else e.SEEDS_A):
                one(block, shape, seed, info, middle=block == "B" and shape == shapes[1])


if __name__ == "__main__":
    main()
