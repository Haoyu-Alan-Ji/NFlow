"""Exploratory sine widths requested after seeing the two prespecified comparisons."""
import argparse
import hashlib
from pathlib import Path

import pandas as pd

from . import base as b, protocol, run, tables, verify

# Evaluation order does not affect the independent continuation from each seed's own step 300.
EXTRA = (3., 2.5, 4., 2.25, 2.75, 3.5, 5.)
WIDTHS = tuple(sorted((1., 2., *EXTRA)))
DATA = b.DATA/"trend"


def config(env, dgp, seed, gate, width):
    """Same original-budget configuration, including its unmodified locked gate-2 reference."""
    assert dgp == "sine" and seed in b.FORMAL
    if gate == b.REQU:
        return b.config(env, dgp, seed, gate, width)
    assert gate == b.SMOOTH and width in WIDTHS
    cfg = b.config(env, dgp, seed, gate, 2.)
    cfg["model"]["gate_scale"] = float(width)
    return cfg


def design_record():
    assert b.lock()["width"] == 2. and b.lock()["main"] == [1., 2.]
    original = b.records("main")
    assert len(original) == 60
    assert len(b.records("transfer")) == 40
    protocol.check_control_table()
    return dict(reason="User requested exploration after seeing the formal sine comparison",
                dgp="sine", extra=list(EXTRA), reuse=[1., 2.], seeds=list(b.FORMAL),
                base="main", transfer="unchanged", last_main=max(r["finished"] for r in original),
                old_lock_sha256=hashlib.sha256((b.DATA/"lock.json").read_bytes()).hexdigest(),
                source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in (Path(__file__), Path(run.__file__))})


def fit_extra(env):
    protocol.write_once("trend_plan.json", design_record())
    for width in EXTRA:
        for seed in b.FORMAL:
            cfg = config(env, "sine", seed, b.SMOOTH, width)
            assert (b.DATA/"main"/str(seed)/"at300.pt").exists()
            run.execute(cfg, "main", "sine", DATA/str(seed))
        print("Completed exploratory width", width, flush=True)


def reload_and_score(env):
    plan = b.load(b.DATA/"trend_plan.json")
    assert plan["payload"] == design_record()
    extra = [b.record(p) for p in sorted(DATA.glob("*/*/fit.npz"))]
    assert plan["payload"]["last_main"] < plan["recorded_utc"] < min(r["started"] for r in extra)
    assert len(extra) == len(EXTRA)*len(b.FORMAL)
    assert all(r["stage"] == "main" and r["gate_type"] == b.SMOOTH and
               r["gate_scale"] in EXTRA for r in extra)
    full = b.records("main")+extra
    assert len({r["config_key"] for r in full}) == len(full)
    checks = []
    for seed in b.FORMAL:
        rows = [r for r in full if r["seed"] == seed]
        assert sorted(r["gate_scale"] for r in rows if r["gate_type"] == b.SMOOTH) == list(WIDTHS)
        checks.append(verify.check_seed("main", seed, rows, env, True, config))
        print("Verified complete width series", seed, flush=True)
    tables.write(b.RESULTS/"trend_checks.csv", pd.DataFrame(checks))
    extra.sort(key=lambda r: (r["gate_scale"], r["seed"]))
    fits, pips = tables.collect(extra, 2., b.ROOT, rescore_device="cuda")
    tables.check_pips(fits, pips)
    tables.write(b.RESULTS/"trend_extra_fits.csv", fits)
    tables.write(b.RESULTS/"trend_extra_inputs.csv", pips)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["run", "verify"])
    args = cli.parse_args()
    b.setup()
    env = b.runtime()
    if args.action == "run":
        fit_extra(env)
    else:
        reload_and_score(env)
