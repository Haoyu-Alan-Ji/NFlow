"""CLI for the sequential, deduplicated simulation. Large artifacts stay under data/."""
import argparse
from datetime import datetime, timezone
import json
from time import perf_counter

import numpy as np
import torch

from .. import design, fit
from ..run import save
from . import base as b, selection as s, training as t
from .scoring import score


def now():
    return datetime.now(timezone.utc).isoformat()


def runtime():
    actual = b.version()
    p = b.DATA/"runtime.json"
    if not p.exists():
        b.write_json(p, dict(started=now(), **actual))
    fixed = json.loads(p.read_text(encoding="utf8"))
    for k in actual.keys()-{"working_tree", "head"}:
        if actual[k] != fixed[k]:
            raise RuntimeError("Frozen runtime mismatch: "+k)
    return fixed


def one(stage, seed, spec, data, env):
    dgp = "product" if stage == "transfer" else "sine"
    cfg = b.config(seed, dgp, spec, env)
    train, test = data["train_idx"], data["test_idx"]
    x, y = data["X"][train], data["y"][train]
    cfg["train_hash"] = fit.fingerprint(x, y)
    cfg["design_hash"] = fit.fingerprint(data["X"], data["noise"], train, test)
    identity = fit.key([b.VERSION, dgp, seed, spec])[:20]
    folder = b.DATA/stage/str(seed)/identity
    path = folder/"fit.npz"
    if path.exists():
        row = b.record(path)
        if row["config_key"] != fit.key(cfg):
            raise ValueError("Different protocol at "+str(path))
        return row
    folder.mkdir(exist_ok=True, parents=True)
    b.write_json(folder/"config.json", cfg)
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    net, pair, init = t.build(x, y, cfg)
    row = dict(stage=stage, dgp=dgp, seed=seed, **spec, path=path.relative_to(b.ROOT).as_posix(),
               config_key=fit.key(cfg), started=now(), **pair, **init, error="", status="ok",
               design_hash=cfg["design_hash"], train_hash=cfg["train_hash"])
    trace, checks, seconds = t.train(net, cfg, folder/"state.pt")
    row.update(train_s=seconds, steps=len(trace), draws=0, end_rng_hash=fit.fingerprint(t.rng(net).numpy()))
    arrays = dict(trace=trace, checks=checks)
    try:
        t.validate(trace, checks, spec["mode"])
        final = t.readout(net, cfg, len(trace))
        row.update(draws=len(final["xi"]), eps_hash=final.pop("eps_hash"))
        arrays.update(final)
        if not all(np.isfinite(v).all() for v in arrays.values()):
            raise FloatingPointError("Nonfinite final draws or density")
        assert (final["correction"] > 0).all() if spec["mode"] == "full" else (final["correction"] == 0).all()
        for name, value in score(data, final["xi"]).items():
            if np.ndim(value) == 0:
                row[name] = np.asarray(value).item()
            else:
                arrays[name] = value
    except FloatingPointError as error:
        row.update(status="failed", error=str(error))
    row.update(total_s=perf_counter()-start, peak_mb=torch.cuda.max_memory_allocated()/2**20,
               finished=now())
    save(path, row=json.dumps(row, sort_keys=True, allow_nan=False), **arrays)
    return row


def batch(stage, seeds, candidates, env):
    dgp = 1. if stage == "transfer" else "sine"
    rows = []
    n = len(seeds)*len(candidates)
    print(now(), stage, n, "scheduled incl. reuse", flush=True)
    for seed in seeds:
        data = design.generate(seed, dgp)
        folder = b.DATA/stage/str(seed)
        if not (folder/"data.npz").exists():
            save(folder/"data.npz", **data)
        group = []
        for spec in candidates:
            row = one(stage, seed, spec, data, env)
            rows.append(row)
            group.append(row)
            if len(rows) % 5 == 0 or len(rows) == n or row["status"] != "ok":
                print(now(), stage, len(rows), "/", n, "seed", seed,
                      "failures", sum(r["status"] != "ok" for r in rows),
                      "last seconds", round(row["total_s"], 2), row["error"], flush=True)
        for k in ("raw_hash", "order_hash", "rng_hash", "end_rng_hash", "train_hash", "design_hash"):
            assert len({r[k] for r in group}) == 1, (k, stage, seed)
        assert len({r["eps_hash"] for r in group if r["status"] == "ok"}) <= 1
    return rows


def development(env):
    rows = batch("screen", b.SCREEN, s.FIRST, env)
    first = s.summarize(rows, s.FIRST, b.SCREEN)
    second = s.second(first)
    s.table("hidden_screen", first)
    rows = batch("screen", b.SCREEN, second, env)
    inputs = s.summarize(rows, second, b.SCREEN)
    grid = s.review(inputs)
    s.table("input_screen", inputs)
    rows = batch("review", b.REVIEW, grid, env)
    review = s.summarize(rows, grid, b.REVIEW)
    selected, reason = s.select(review)
    s.table("review", review)
    lock = dict(selected=selected, reason=reason, first=first, inputs=inputs, review=review,
                protocol=b.config(b.FORMAL[0], "sine", selected, env),
                screen_seeds=b.SCREEN, review_seeds=b.REVIEW, formal_seeds=b.FORMAL,
                main=s.formal(selected), transfer=[selected])
    p = b.DATA/"lock.json"
    if p.exists():
        previous = b.lock()
        del previous["locked_utc"]
        assert fit.key(previous) == fit.key(lock)
    else:
        if any(b.records(stage) for stage in ("main", "transfer")):
            raise RuntimeError("Formal results predate lock")
        b.write_json(p, dict(locked_utc=now(), **lock))
    print("LOCK", b.lock()["locked_utc"], selected, reason, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("development", "main", "transfer", "all"))
    phase = parser.parse_args().stage
    b.setup()
    env = runtime()
    if phase in ("development", "all"):
        development(env)
    if phase in ("main", "all"):
        lock = b.lock()
        assert lock["main"] == s.formal(lock["selected"])
        batch("main", b.FORMAL, lock["main"], env)
    if phase in ("transfer", "all"):
        lock = b.lock()
        done = b.records("main")
        assert len(done) == len(lock["main"])*len(b.FORMAL)
        for spec in lock["main"]:
            assert sorted(r["seed"] for r in done if s.same(r, spec)) == list(b.FORMAL)
        assert lock["transfer"] == [lock["selected"]]
        batch("transfer", b.FORMAL, [lock["selected"]], env)


if __name__ == "__main__":
    main()
