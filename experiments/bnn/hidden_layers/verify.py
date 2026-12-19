"""Recheck all saved natural readouts. No optimizer updates or file writes."""
import argparse
from functools import lru_cache
import json
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import numpy as np

from . import engine as e, starts


@lru_cache(None)
def training_rng(seed, width):
    """Reconstruct the generator states independently of diagnostics and optimization."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    states = {0: gen.get_state()}
    for step in range(1, 1001):
        if width:
            torch.randn(32, width, generator=gen, device="cuda", dtype=torch.float32)
        if step in (40, 120, 1000):
            states[step] = gen.get_state()
    return states


def reload(path, step, model, config, cfg):
    # Memory map once. Only scalar Adam step counters are needed from its two moment buffers.
    ck = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    assert ck["step"] == step and ck["config"] == config, path
    assert ck["options"] == model.options and not ck["custom_slab"], path
    assert model.layout == e.Layout(**ck["layout"]) == e.Layout(**cfg["layout"]), path
    assert model.flow.K == 6 and model.layout.widths == (20, 20, 20, 1)
    assert model.decoder.gate_type == "smooth_step" and model.decoder.gate_scale == 1.
    state = ck["state"]
    for name in ("X", "y", "sigma2", "decoder.thresholds", "decoder.node_ids", "flow.orderings"):
        assert torch.equal(state[name], model.state_dict()[name].cpu()), (path, name)
    assert e.fingerprint(state["flow.orderings"].numpy()) == cfg["order_hash"]
    opt = ck["optimizer"]
    assert len(opt["state"]) == len(list(model.parameters()))
    assert set(opt["state"]) == set(opt["param_groups"][0]["params"])
    assert all(v["step"].item() == step for v in opt["state"].values())
    dim = cfg["common_dim"]
    assert torch.equal(ck["cuda"], training_rng(cfg["train_seed"], dim)[step]), path
    assert torch.equal(ck["extra"], training_rng(cfg["extra_train_seed"], model.layout.dim-dim)[step]), path
    model.load_state_dict(state, strict=True)


def natural(model, eps, test):
    xi, q = e.sample(model, eps)
    assert len(xi) == 500 and torch.isfinite(q).all()
    dec = model.decoder
    ev = dec.events(xi)
    counts = np.column_stack([e.as_array(a.sum(1)) for a in dec.by_layer(ev["active"])])
    paths = counts.prod(1)
    pip = e.as_array(ev["active"].float().mean(0))
    obs = dict(pred=e.as_array(dec(test, xi).mean(0)), group_pip=pip, pip=pip[:20],
               node_pip=e.as_array(ev["active"][:, 20:]).mean(0),
               group_gate=e.as_array(ev["gate"].mean(0)), draw_open=counts, draw_paths=paths,
               no_path=(paths == 0).mean(), path_density=paths.mean()/8000)
    return obs, xi, ev


def match(rec, step, obs):
    index, = np.flatnonzero((rec["step"] == step) & ~rec["applied"])
    for name, actual in obs.items():
        np.testing.assert_array_equal(rec[name][index], actual, err_msg=f"{step} {name}")
    if step:
        assert rec["n_selected"][index] == (obs["pip"] > .5).sum()


def check_data(case, data, seed):
    for path, expected in ((case/"data.npz", data),
                           (case/"N2000/data.npz", starts.extend(data, seed))):
        actual = e.read(path)
        for k, v in expected.items():
            np.testing.assert_array_equal(v, actual[k], err_msg=f"{path} {k}")
    return actual


@torch.no_grad()
def verify(shape, seed):
    case = e.DATA/shape/str(seed)
    data, old, orig = e.old_case(shape, seed)
    enlarged = check_data(case, data, seed)
    tr = data["train"]
    base = e.small.start_model(data["X"][tr], data["y"][tr], orig)
    test = torch.as_tensor(data["X"][data["test"]], device=base.X.device)
    common = base.layout.dim
    states = training_rng(orig["train_seed"], common)
    assert e.fingerprint(states[0].numpy()) == old["start_rng"]
    assert e.fingerprint(states[1000].numpy()) == old["end_rng"]
    count = 0
    for branch in e.BRANCHES:
        path = case/branch
        fork = branch in e.FORKS
        if branch == "N2000":
            rows = enlarged["train"]
            model = e.small.start_model(enlarged["X"][rows], enlarged["y"][rows], orig)
        else:
            model = starts.build(base, "D" if fork else branch, orig)
        with np.load(path/"fit.npz", allow_pickle=False) as rec:
            config = str(rec["config"])
            cfg = json.loads(config)
            assert (cfg["seed"], cfg["shape"], cfg["branch"]) == (seed, shape, branch)
            assert cfg["train"] == orig["train"] and cfg["model"] == orig["model"]
            assert (cfg["train_seed"], cfg["diagnostic_seed"]) == (orig["train_seed"], orig["diagnostic_seed"])
            assert cfg["common_dim"] == common and cfg["paired_draws"] == 500
            assert (cfg["extra_train_seed"], cfg["extra_diag_seed"]) == (740000+seed, 750000+seed)
            assert cfg["init_hash"] == e.fingerprint(*(e.as_array(v) for v in model.parameters()))
            assert cfg["train_hash"] == e.fingerprint(e.as_array(model.X), e.as_array(model.y))
            assert rec["end_rng"].item() == old["end_rng"]
            eps = e.eval_noise(model, cfg)
            if branch == "D":
                common_eps = eps
            assert torch.equal(eps[:, :common], common_eps)
            if branch in ("P95A", "P95B"):
                init = starts.initial(model)
                obs, _, ev = natural(model, eps, test)
                obs["pip"] = e.small.opening(model)[0]
                match(rec, 0, obs)
                np.testing.assert_allclose(init["pip_mean"], .95, rtol=0., atol=1e-7)
                if branch == "P95A":
                    scale, margins, active = .5/init["margin_mean"], ev["margin"], ev["active"]
                else:
                    assert torch.equal(active, ev["active"]), path
                    torch.testing.assert_close(ev["margin"][:, 20:], margins[:, 20:]*scale,
                                               rtol=0., atol=1e-6)
                    assert torch.equal(ev["margin"][:, :20], margins[:, :20])
            for step in (40, 120, 1000):
                if step == 40 and fork:
                    assert cfg["parent"] == "D/epoch40.pt"
                    match(rec, 40, parent)
                    continue
                reload(path/f"epoch{step}.pt", step, model, config, cfg)
                obs, xi, _ = natural(model, eps, test)
                match(rec, step, obs)
                if step == 40 and branch == "D":
                    parent = obs
                if step == 1000:
                    np.testing.assert_array_equal(e.as_array(xi), rec["xi"])
                    if branch == "D":
                        np.testing.assert_array_equal(e.as_array(xi), old["xi"])
                count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Verify only linear 811")
    pilot = parser.parse_args().pilot
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    cases = [("linear", 811)] if pilot else [(s, n) for s in e.SHAPES for n in e.SEEDS]
    start = e.clock("cuda")
    total = sum(verify(shape, seed) for shape, seed in cases)
    expected = len(cases)*len(e.BRANCHES)
    assert total == expected*3 - len(cases)*len(e.FORKS)
    print(f"Verified {expected} trajectories, {total} distinct checkpoints, "
          f"{3*expected} natural readouts, {len(cases)} P95A/B pairs and N2000 extensions "
          f"in {e.clock('cuda')-start:.2f}s.")


if __name__ == "__main__":
    main()
