"""Original-gate confirmation, paired development, locked direct and transfer fits."""
import argparse
import datetime
import json

import numpy as np
import torch

from .. import design, fit
from ..run import save
from . import base as b, training as tr
from .scoring import score


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def previous(stage, seed):
    if stage == "development":
        return None
    name = "sine" if stage == "main" else "t1.00"
    paths = list((b.ROOT/"data/bnn"/str(seed)/name).glob("*/fit.npz"))
    if paths:
        assert len(paths) == 1
        return paths[0]


def confirm(r, arrays, ref):
    if ref is not None:
        with np.load(ref) as z:
            for name in ("init_hash", "order_hash", "rng_hash", "end_rng_hash", "design_hash"):
                assert r[name] == str(z[name]), name
            for k, old in (("test_pred", "pred_full"), ("pip", "pip"), ("selected", "selected"),
                           ("trace", "trace"), ("path_draws", "path_draws")):
                np.testing.assert_array_equal(arrays[k], z[old], err_msg=k)
            np.testing.assert_allclose([r["r2"], r["mse"]], [z["full_r2"], z["full_mse"]], atol=1e-12, rtol=0)
        r["source"] = "verified archive + replay for missing draws and optimizer"
    pinned = b.DATA/"replay"/(r["dgp"]+"_"+str(r["seed"])+".npz")
    if pinned.exists():
        with np.load(pinned) as z:
            for k in z.files:
                if k.endswith("_hash"):
                    assert r[k] == str(z[k]), (k, r[k], str(z[k]))
            for k, old in (("xi", "xi"), ("test_pred", "prediction"), ("pip", "pip"), ("selected", "selected")):
                np.testing.assert_array_equal(arrays[k], z[old], err_msg=k)
        r["pinned_replay"] = True


def one(env, stage, seed, width=None):
    assert seed in (b.DEV if stage == "development" else b.FORMAL)
    dgp = "product" if stage == "transfer" else "sine"
    if width is not None and stage != "development":
        assert width in ([b.lock()["width"]] if stage == "transfer" else [1., 2., b.lock()["width"]])
    gate, scale = (b.REQU, 1.) if width is None else (b.SMOOTH, float(width))
    cfg = b.config(env, dgp, seed, gate, scale)
    return execute(cfg, stage, dgp, b.DATA/stage/str(seed))


def execute(cfg, stage, dgp, destination):
    """Use the original split and warm state even for separately archived exploratory widths."""
    seed = cfg["seed"]
    gate, scale = cfg["model"]["gate_type"], cfg["model"]["gate_scale"]
    folder = b.DATA/stage/str(seed)
    path = destination/fit.key(cfg)[:20]/"fit.npz"
    warm = folder/"at300.pt"
    if path.exists():
        r = b.record(path)
        assert r["config_key"] == fit.key(cfg)
        return r
    data = design.generate(seed, cfg["t"])
    idx = data["train_idx"]
    x, y = data["X"][idx], data["y"][idx]
    if not (folder/"data.npz").exists():
        save(folder/"data.npz", **data)
    b.write_json(path.parent/"config.json", cfg)
    start = now()
    net, opt, init = tr.prepare(x, y, cfg)
    r = dict(stage=stage, dgp=dgp, seed=seed, gate_type=gate, gate_scale=scale, status="ok", error="",
             path=path.relative_to(b.ROOT).as_posix(), config_key=fit.key(cfg), **init,
             started=start, source="new", pinned_replay=False,
             design_hash=fit.fingerprint(data["X"], data["noise"], idx, data["test_idx"]))
    if warm.exists():
        ready = tr.restore(net, opt, cfg, init, warm)
    else:
        assert gate == b.REQU
        ready = tr.warm(net, opt, cfg, init, warm)
    xi, trace, info, rng = tr.finish(net, opt, cfg, *ready)
    r.update(info)
    arrays = dict(xi=xi.cpu().numpy(), trace=trace)
    if not np.isfinite(trace).all() or not torch.isfinite(xi).all():
        r.update(status="failed", error="Non-finite objective or posterior draw")
    else:
        try:
            metrics = score(data, xi, gate, scale)
            for k, value in metrics.items():
                if np.isscalar(value):
                    r[k] = np.asarray(value).item()
                else:
                    arrays[k] = value
        except FloatingPointError as exc:
            r.update(status="failed", error=str(exc))
    tr.dump(path.with_name("final.pt"), dict(gate_type=gate, gate_scale=scale, step=r["steps"],
                                             state=net.state_dict(), rng=rng))
    if gate == b.REQU:
        confirm(r, arrays, previous(stage, seed))
    r.update(finished=now())
    save(path, row=json.dumps(r, sort_keys=True, allow_nan=False), **arrays)
    print(now(), stage, seed, gate, scale, r["status"], round(r["train_s"], 1),
          r["source"], flush=True)
    return r


def controls(env):
    for stage, seed in (("main", 561), ("transfer", 561), ("transfer", 562)):
        r = one(env, stage, seed)
        assert r["pinned_replay"]
    for stage in ("main", "transfer"):
        for seed in b.FORMAL:
            one(env, stage, seed)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("controls", "development", "main", "transfer", "paired"))
    args = cli.parse_args()
    b.setup()
    env = b.runtime()
    if args.stage == "controls":
        controls(env)
        return
    from . import protocol
    protocol.check_control_table()
    if args.stage in ("development", "paired"):
        for seed in b.DEV:
            for width in (None, *b.WIDTHS):
                one(env, "development", seed, width)
        protocol.select()
    if args.stage in ("main", "paired"):
        for seed in b.FORMAL:
            for width in sorted({1., 2., b.lock()["width"]}):
                one(env, "main", seed, width)
    if args.stage in ("transfer", "paired"):
        assert len(b.records("main")) == len(b.FORMAL)*(1+len({1., 2., b.lock()["width"]}))
        for seed in b.FORMAL:
            one(env, "transfer", seed, b.lock()["width"])


if __name__ == "__main__":
    main()
