"""Read-only checks, arbitrary held-out prediction and independent checkpoint replay."""
import argparse
import json

import numpy as np
import torch

from ..fit import fingerprint, key
from ..poly_transfer import basis, common
from ..run import read
from . import base, evaluate, model, training


def frozen(saved):
    """Resolve exactly the same archived estimator, without training data or truth."""
    cfg = saved["info"]["static"]
    case = ("formal", cfg["shape"], cfg["seed"], cfg["n"])
    teacher = basis.Teacher.load(read(base.previous.folder(case)/"poly/teacher.npz"))
    if fingerprint(teacher.terms, teacher.beta) != cfg["teacher"]:
        raise ValueError("The frozen feature map has changed")
    return teacher


@torch.no_grad()
def predict(path, x, device="cuda"):
    """Use the retained joint posterior draws at arbitrary new original inputs."""
    saved = training.load(path)
    cfg = saved["info"]["static"]
    teacher = frozen(saved) if cfg["method"]=="assisted" else None
    k = cfg["spec"]["layout"]["k"]
    dec = model.decoder(cfg["width"], k, device)
    draws = torch.as_tensor(saved["draws"], device=device)
    if k:
        return evaluate._assisted_mean(model.components(teacher), dec, draws,
                                       torch.as_tensor(x, device=device), 1024)[0].cpu().numpy()
    xt = torch.as_tensor(x, device=device, dtype=torch.float32)
    return torch.cat([dec(chunk, draws).double().mean(0) for chunk in xt.split(1024)]).cpu().numpy()


def replay(case, width, method, step, data, record):
    """Regenerate 500 draws from the saved model; compare both readouts and Sobol losses."""
    seed = case[2]
    path = base.folder(case)/method/f"{step}.pt"
    saved = training.load(path)
    teacher = frozen(saved)
    tr = data["train"]
    x, y = data["X"][tr], data["y"][tr]
    g = model.features(teacher, x) if method == "assisted" else None
    net = model.initialize(x, y, seed, width, g, float(teacher.beta@teacher.beta))
    net.load_state_dict(saved["state"])
    xi = training.readout(net.eval(), seed)
    torch.testing.assert_close(xi, saved["draws"], rtol=0, atol=0)
    del net
    test = data["X"][data["test"]]
    np.testing.assert_allclose(predict(path, test), record["test_pred"], rtol=1e-11, atol=1e-11)
    result = evaluate.score(data, teacher, xi.numpy(), width, case[1], method=="assisted")
    for k, v in result.items():
        np.testing.assert_allclose(v, record[k], rtol=1e-11, atol=1e-11)


def check(case, width, data, x, y, teacher, method, tag):
    trace = None
    rows = []
    for step in base.BUDGETS:
        path = base.folder(case)/method/f"{step}.pt"
        scores = read(path.parent.parent/"scores"/f"{method}_{step}.npz")
        assert scores["protocol"] == tag
        if scores.get("failure"):
            print("recorded failure", case, method, step, scores["failure"])
            continue
        s = training.load(path)
        info = s["info"]
        cfg = info["static"]
        assert info["step"] == step and cfg["tag"] == tag and info["signature"] == key(cfg)
        assert cfg["train"] == fingerprint(x, y)
        assert cfg["teacher"] == fingerprint(teacher.terms, teacher.beta)
        assert cfg["seed"] == case[2] and cfg["method"] == method and cfg["width"] == width
        assert all(v["step"].item() == step for v in s["optimizer"]["state"].values())
        assert len(s["optimizer"]["state"]) == len(s["optimizer"]["param_groups"][0]["params"])
        np.testing.assert_array_equal(x, s["state"]["X"].numpy())
        np.testing.assert_array_equal(y.astype(np.float32), s["state"]["y"].numpy())
        if method == "assisted" and not teacher.constant:
            np.testing.assert_array_equal(model.features(teacher, x).astype(np.float32),
                                          s["state"]["g"].numpy())
        else:
            assert "g" not in s["state"]
        assert s["trace"].shape == (step, 4) and torch.isfinite(s["trace"]).all()
        if trace is not None:
            assert torch.equal(trace, s["trace"][:len(trace)])
        trace = s["trace"].clone()
        xi = s["draws"].numpy()
        assert xi.shape == (500, scores["latent_dim"]) and np.isfinite(xi).all()
        assert scores["draws_hash"] == info["draws_hash"] == fingerprint(xi)
        assert info["streams"]["rng"] == fingerprint(s["device_rng"].numpy())
        # Directly count latent events, independently of the decoder implementation.
        active = xi[:, -2-2*width:-2] > xi[:, -1:]
        np.testing.assert_allclose(active.mean(0), scores["hidden_pip"], rtol=0, atol=2e-16)
        np.testing.assert_array_equal(active.sum(0), np.rint(500*scores["hidden_pip"]))
        count = active.reshape(500, 2, width).sum(2)
        np.testing.assert_array_equal(count, scores["hidden_counts"])
        np.testing.assert_array_equal(count.mean(0), [scores["h1"], scores["h2"]])
        assert scores["loss"].shape == scores["hidden_loss"].shape == (8,)
        for k, loss in (("population_r2", "loss"), ("hidden_r2", "hidden_loss")):
            np.testing.assert_allclose(scores[k], 1-scores[loss].mean()/2.25, atol=1e-13)
        assert scores["points_each"] == 16384 and scores["sobol_seed"] == 5383120
        np.testing.assert_array_equal(scores["test_y"], data["y"][data["test"]])
        if step == 1000 and method == "plain":
            from .run import compare_plain
            compare_plain(case, width, trace, s["draws"], info["streams"])
        rows.append((step, info["streams"]["rng"], scores))
        del s, xi
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Also rebuild seed 32001 for both budgets and models")
    args = parser.parse_args()
    if args.replay:
        common.setup()
    protocol = json.loads((base.DATA/"protocol.json").read_text(encoding="utf8"))
    tag = key(protocol)
    for name, digest in protocol["source"].items():
        assert digest == common.digest(base.HERE/(name+".py"))
    n, replayed = 0, 0
    for case, width in base.cases():
        data, x, y, teacher, rec = base.inputs(case)
        shared = {}
        for method in ("plain", "assisted"):
            for step, rng, scores in check(case, width, data, x, y, teacher, method, tag):
                assert rng == shared.setdefault(step, rng)
                n += 1
                if args.replay and case[2] == base.SEEDS[0]:
                    replay(case, width, method, step, data, scores)
                    replayed += 1
        print("checked", case, n, "regenerated", replayed, flush=True)
    print(tag, "checkpoints", n, "independent replays", replayed)


if __name__ == "__main__":
    main()
