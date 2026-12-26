"""Check paired streams, original initialization, checkpoints, budgets and selection independently."""
import argparse
import hashlib

import numpy as np
import pandas as pd
import torch

from .. import fit, design
from . import base as b, training as tr, protocol, tables
from .discrepancy import stream


def check_streams(env):
    comparisons = []
    versions = [tables.read(b.DATA/("stream_"+k+".csv")).set_index("seed") for k in ("archive", "local_cpu")]
    for seed in b.FORMAL:
        original, local = [s.loc[seed] for s in versions]
        d = design.generate(seed, "sine")
        train = d["train_idx"]
        net, _, _ = tr.prepare(d["X"][train], d["y"][train], b.config(env, "sine", seed, b.REQU, 1.))
        actual = stream(net, "cuda")
        paired, = [r for r in b.records("main") if r["seed"] == seed and r["gate_type"] == b.REQU]
        assert paired["init_hash"] == actual["init_hash"]
        row = dict(seed=seed)
        for key, attr in actual.items():
            row["same_cpus_"+key] = int(original[key] == local[key])
            row["same_local_cpu_gpu_"+key] = int(local[key] == attr)
        comparisons.append(row)
    df = pd.DataFrame(comparisons)
    print(df.drop(columns="seed").sum().to_string())
    tables.write(b.RESULTS/"initial_streams.csv", df)


def check_seed(stage, seed, rows, env, reload, make_config=b.config):
    data = design.generate(seed, 1. if stage == "transfer" else "sine")
    d = b.DATA/stage/str(seed)
    with np.load(d/"data.npz") as z:
        for k in ("X", "signal", "noise", "y", "test_idx", "train_idx", "feature_true"):
            np.testing.assert_array_equal(z[k], data[k])
    train, test = data["train_idx"], data["test_idx"]
    assert len(train) == 4000 and len(test) == 1000
    np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(5000))
    ref, = [r for r in rows if r["gate_type"] == b.REQU]
    with np.load(b.ROOT/ref["path"]) as z:
        shared = z["trace"][:300]
    if reload:
        w = torch.load(d/"at300.pt", map_location="cpu", weights_only=True)
        assert w["step"] == 300
        np.testing.assert_array_equal(w["trace"], shared)
        assert all(ref[k] == v for k, v in w["hashes"].items())
        del w
    for r in rows:
        path = b.ROOT/r["path"]
        cfg = make_config(env, r["dgp"], seed, r["gate_type"], r["gate_scale"])
        assert fit.key(cfg) == fit.key(b.load(path.with_name("config.json"))) == r["config_key"]
        assert path.parent.name == fit.key(cfg)[:20]
        assert r["design_hash"] == fit.fingerprint(data["X"], data["noise"], train, test)
        assert r["train_hash"] == fit.fingerprint(data["X"][train], data["y"][train])
        for k in ("init_hash", "order_hash", "rng_hash", "warm_param_hash", "warm_adam_hash", "warm_rng_hash",
                  "final_rng_hash", "end_rng_hash"):
            assert ref[k] == r[k], (k, stage, seed)
        assert r["steps"] == 2000 and r["draws"] == 500
        with np.load(path) as z:
            assert z["trace"].shape == (2000,)
            np.testing.assert_array_equal(z["trace"][:300], shared)
            if r["status"] == "failed":
                assert r["error"]
                continue
            assert np.isfinite(z["trace"]).all()
            assert z["xi"].shape == (500, 4703)
            np.testing.assert_array_equal(z["selected"], np.flatnonzero(z["pip"] > .5)+1)
            if reload:
                net, _, init = tr.prepare(data["X"][train], data["y"][train], cfg)
                assert all(r[k] == v for k, v in init.items())
                xi = tr.reload_final(net, cfg, path.with_name("final.pt"))
                assert tr.digest(net.parameters()) == r["final_param_hash"]
                np.testing.assert_array_equal(xi.cpu().numpy(), z["xi"])
                assert fit.fingerprint(torch.cuda.get_rng_state().numpy()) == r["end_rng_hash"]
                with torch.no_grad():
                    x = torch.as_tensor(data["X"][test], device="cuda")
                    out = net.decoder(x, xi).mean(0).cpu().numpy()
                    np.testing.assert_array_equal(out, z["test_pred"])
                del xi, net
    return dict(stage=stage, seed=seed, n=len(rows), n_failed=sum(r["status"] != "ok" for r in rows),
                same_first_300=1, same_warm_adam=1, same_initialization=1, same_rng=1,
                steps=2000, draws=500, checkpoint_reload=int(reload))


def verify(env, reload):
    rule = b.load(b.DATA/"selection_rule.json")
    lock = b.lock()
    dev = b.records("development")
    assert rule["recorded_utc"] <= min(r["started"] for r in dev)
    assert max(r["finished"] for r in dev) <= lock["locked_utc"]
    assert lock["width"] == protocol.choose(pd.DataFrame(dev))[1]
    fits = tables.read(b.RESULTS/"fits.csv")
    development = fits[fits.stage == "development"]
    choice, width, fallback = protocol.choose(development)
    assert width == lock["width"] and fallback == lock["fallback"]
    # "selected" here is a 0/1 width flag, unlike the input-index lists in per-seed tables.
    stored = tables.read(b.RESULTS/"width_choice.csv").astype({"selected": int})
    pd.testing.assert_frame_equal(choice, stored, check_dtype=False, atol=1e-12, rtol=1e-12)
    main = b.records("main")
    transfer = b.records("transfer")
    assert max(r["finished"] for r in main+transfer if r["gate_type"] == b.REQU) < rule["recorded_utc"]
    assert lock["locked_utc"] < min(r["started"] for r in main if r["gate_type"] == b.SMOOTH)
    assert max(r["finished"] for r in main) < min(r["started"] for r in transfer if r["gate_type"] == b.SMOOTH)
    assert {r["gate_scale"] for r in transfer if r["gate_type"] == b.SMOOTH} == {width}
    checks = []
    for stage, rows in (("development", dev), ("main", main), ("transfer", transfer)):
        seeds = b.DEV if stage == "development" else b.FORMAL
        for seed in seeds:
            subset = [r for r in rows if r["seed"] == seed]
            checks.append(check_seed(stage, seed, subset, env, reload))
        print("Verified", stage, len(rows), "fits", flush=True)
    assert len({r["config_key"] for r in dev+main+transfer}) == len(fits)
    checks = pd.DataFrame(checks)
    if reload:
        tables.write(b.RESULTS/"checks.csv", checks)
    hashes = env["source_sha256"].copy()
    for p in sorted((b.ROOT/"experiments/bnn/gate_reproduction").glob("*.py")):
        hashes[p.relative_to(b.ROOT).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    pd.DataFrame(sorted(hashes.items()), columns=["source", "sha256"]).to_csv(b.RESULTS/"sources.csv", index=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--reload", action="store_true")
    cli.add_argument("--streams", action="store_true")
    args = cli.parse_args()
    b.setup()
    if args.streams:
        check_streams(b.runtime())
    else:
        verify(b.runtime(), args.reload)
