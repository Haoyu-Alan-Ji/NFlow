"""Check the entire local experiment and export small development and clock tables."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json

import numpy as np

from .. import design, fit
from . import base as b, selection as s, training as t

ID = ("stage", "dgp", "seed", "mode", "ax", "a1", "a2")
DEV_FIELDS = (*ID, "status", "steps", "draws", "r2", "mse", "tpr", "fp", "h1", "h2",
              "hidden", "no_path", "negative", "near_constant", "empty", "all_selected", "train_s", "total_s", "peak_mb")
INIT = [when+"_"+layer+"_"+what for when in ("before", "after") for layer in ("x", "h1", "h2")
        for what in ("loc", "margin", "open", "gate")]


def check_selection(screen, review, lock):
    first = s.summarize(screen, s.FIRST, b.SCREEN)
    second = s.second(first)
    assert len(screen) == len(b.SCREEN)*(len(s.FIRST)+sum(c["ax"] != 0. for c in second))
    inputs = s.summarize(screen, second, b.SCREEN)
    grid = s.review(inputs)
    assert len(review) == len(grid)*len(b.REVIEW)
    candidates = s.summarize(review, grid, b.REVIEW)
    selected, reason = s.select(candidates)
    assert lock["first"] == first and lock["inputs"] == inputs and lock["review"] == candidates
    assert lock["selected"] == selected and lock["reason"] == reason
    assert lock["main"] == s.formal(selected) and lock["transfer"] == [selected]
    for name, expected in (("hidden_screen", first), ("input_screen", inputs), ("review", candidates)):
        with (b.RESULTS/(name+".csv")).open(encoding="utf8") as f:
            assert list(csv.DictReader(f)) == [{k: str(v) if v is not None else "" for k, v in r.items()}
                                                for r in expected]


def check_plan(groups, lock):
    check_selection(groups["screen"], groups["review"], lock)
    assert max(r["finished"] for r in groups["screen"]) < min(r["started"] for r in groups["review"])
    assert max(r["finished"] for r in groups["review"]) < lock["locked_utc"]
    assert lock["locked_utc"] < min(r["started"] for r in groups["main"])
    assert max(r["finished"] for r in groups["main"]) < min(r["started"] for r in groups["transfer"])
    for phase in ("main", "transfer"):
        assert len(groups[phase]) == len(b.FORMAL)*len(lock[phase])
        for spec in lock[phase]:
            assert sorted(row["seed"] for row in groups[phase] if s.same(row, spec)) == list(b.FORMAL)


def check_data(stage, seed):
    d = design.generate(seed, 1. if stage == "transfer" else "sine")
    with np.load(b.DATA/stage/str(seed)/"data.npz") as stored:
        for k, v in d.items():
            np.testing.assert_array_equal(v, stored[k])
    tr, te = d["train_idx"], d["test_idx"]
    assert len(tr) == 4000 and len(te) == 1000
    np.testing.assert_array_equal(np.sort(np.r_[tr, te]), np.arange(5000))
    return d["X"][tr], d["y"][tr], fit.fingerprint(d["X"], d["noise"], tr, te)


def check_row(row, data, env, reload):
    x, y, design_hash = data
    path = b.ROOT/row["path"]
    cfg = json.loads(path.with_name("config.json").read_text(encoding="utf8"))
    spec = s.spec(s.pos(row), row["mode"])
    assert row["dgp"] == ("product" if row["stage"] == "transfer" else "sine")
    expected = b.config(row["seed"], row["dgp"], spec, env)
    expected.update(train_hash=fit.fingerprint(x, y), design_hash=design_hash)
    assert fit.key(expected) == fit.key(cfg) == row["config_key"]
    assert row["design_hash"] == design_hash and row["train_hash"] == expected["train_hash"]
    np.testing.assert_allclose([row["after_"+k+"_loc"] for k in ("x", "h1", "h2")],
                               s.pos(row), rtol=0, atol=2e-7)
    if row["status"] != "ok":
        assert row["error"]
        return
    assert (row["steps"], row["draws"]) == (1000, 500)
    with np.load(path) as z:
        trace, checks = z["trace"], z["checks"]
        t.validate(trace, checks, row["mode"])
        assert z["xi"].shape == z["raw"].shape == (500, b.LAYOUT.dim)
        if row["mode"] == "full":
            assert np.all(z["correction"] > 0)
            w, bias = b.LAYOUT.blocks[-1]
            outside = np.ones(b.LAYOUT.dim, bool)
            outside[w] = outside[bias] = False
            np.testing.assert_array_equal(z["xi"][:, outside], z["raw"][:, outside])
        else:
            np.testing.assert_array_equal(z["xi"], z["raw"])
            np.testing.assert_array_equal(z["correction"], 0.)
        if reload:
            net, info, diag = t.build(x, y, cfg)
            assert all(row[k] == value for k, value in {**info, **diag}.items())
            step, old, info, _ = t.restore(path.with_name("state.pt"), net, cfg)
            assert step == 1000 and row["end_rng_hash"] == fit.fingerprint(t.rng(net).numpy())
            np.testing.assert_array_equal(old, trace)
            np.testing.assert_array_equal(info, checks)
            final = t.readout(net, cfg, step)
            assert final.pop("eps_hash") == row["eps_hash"]
            for name, value in final.items():
                np.testing.assert_array_equal(value, z[name])
        return checks


def check_pairing(group):
    for k in ("train_hash", "design_hash", "raw_hash", "order_hash", "rng_hash", "end_rng_hash", "eps_hash"):
        assert len({r[k] for r in group if k in r}) <= 1
    for p in set(map(s.pos, group)):
        subset = [r for r in group if s.pos(r) == p]
        assert len({r["init_hash"] for r in subset if r["mode"] != "ordinary"}) <= 1
        for k in INIT:
            assert len({r[k] for r in subset}) == 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reload", action="store_true", help="Regenerate all final draws from local checkpoints")
    args = parser.parse_args()
    if args.reload:
        b.setup()
    groups = {stage: b.records(stage) for stage in b.STAGES}
    lock = b.lock()
    check_plan(groups, lock)
    env = lock["protocol"]["runtime"]
    hashes = env["source_sha256"].copy()
    for k, digest in hashes.items():
        assert hashlib.sha256((b.ROOT/k).read_bytes()).hexdigest() == digest, k
    for p in sorted((b.ROOT/"experiments/bnn/persistent_cp").glob("*.py")):
        hashes[p.relative_to(b.ROOT).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    rows = [r for group in groups.values() for r in group]
    assert len({(r["dgp"], r["seed"], s.pos(r), r["mode"]) for r in rows}) == len(rows)
    clock_data = defaultdict(list)
    for phase, group in groups.items():
        for seed in sorted({r["seed"] for r in group}):
            subset = [r for r in group if r["seed"] == seed]
            data = check_data(phase, seed)
            check_pairing(subset)
            for row in subset:
                checks = check_row(row, data, env, args.reload)
                if checks is not None:
                    clock_data[phase, row["mode"]].append(checks)
        print(phase, len(group), "verified", flush=True)
    clocks = []
    for (phase, mode), values in sorted(clock_data.items()):
        a = np.stack(values)
        for step, stats in zip(b.CLOCKS, a.transpose(1, 0, 2)):
            clocks.append(dict(stage=phase, mode=mode, n=len(a), step=step, t=t.clock(mode, step),
                               correction_mean=stats[:, 2].mean(), correction_min=stats[:, 2].min(),
                               max_abs_change=stats[:, 3].max()))
    s.table("clocks", clocks)
    s.table("initialization", rows, (*ID, *INIT))
    s.table("development", groups["screen"]+groups["review"], DEV_FIELDS)
    s.table("failures", [r for r in rows if r["status"] != "ok"], (*ID, "steps", "draws", "error"))
    s.table("sources", [dict(path=k, sha256=v) for k, v in sorted(hashes.items())])
    print("verified", len(rows), "fits. Reload:", args.reload, "Lock UTC", lock["locked_utc"])


if __name__ == "__main__":
    main()
