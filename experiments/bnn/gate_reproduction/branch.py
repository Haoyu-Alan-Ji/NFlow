"""A paired, uninterrupted ReQU control versus restart. Check all width settings at step 300."""
import numpy as np
import torch

from .. import design
from . import base as b, training as tr
from .protocol import utc


def branch_check():
    b.setup()
    env = b.runtime()
    seed = 561
    row, = [r for r in b.records("main") if r["seed"] == seed and r["gate_type"] == b.REQU]
    assert row["pinned_replay"]
    d = design.generate(seed, "sine")
    x, y = (d[k][d["train_idx"]] for k in ("X", "y"))
    cfg = b.config(env, "sine", seed, b.REQU, 1.)
    net, opt, init = tr.prepare(x, y, cfg)
    path = b.DATA/"main"/str(seed)/"at300.pt"
    ready = tr.restore(net, opt, cfg, init, path)
    xi, trace, info, _ = tr.finish(net, opt, cfg, *ready)
    with np.load(b.ROOT/row["path"]) as z:
        np.testing.assert_array_equal(z["trace"], trace)
        np.testing.assert_array_equal(z["xi"], xi.cpu().numpy())
    for k, v in info.items():
        if k.endswith("_hash") or k in ("steps", "draws"):
            assert row[k] == v
    del xi, net, opt, ready
    check = dict(seed=seed, restarted="exact equality at 2000: model, Adam, RNG, 2000 objectives, 500 draws",
                 warm=[], **{k: v for k, v in info.items() if k.endswith("_hash")})
    print("Uninterrupted and resumed ReQU identical", flush=True)
    for width in b.WIDTHS:
        gate_cfg = b.config(env, "sine", seed, b.SMOOTH, width)
        net, opt, paired = tr.prepare(x, y, gate_cfg)
        assert init == paired
        graph, actual, _, state = tr.warm(net, opt, gate_cfg, paired)
        np.testing.assert_array_equal(trace[:300], actual[:300].cpu().numpy())
        for k in state:
            assert state[k] == row[k]
        check["warm"].append(dict(width=width, **state))
        print(width, "all-on trace, parameters, Adam, stream match", flush=True)
        del net, opt, graph, actual
    b.write_json(b.DATA/"branch_check.json", dict(completed=utc(), **check))


if __name__ == "__main__":
    branch_check()
