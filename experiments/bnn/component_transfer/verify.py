"""Read-only evidence checks. No optimization and no selection by held-out data."""
import argparse
from collections import Counter, defaultdict
import json

import numpy as np

from . import base as c, protocol, run, prepare, evaluate, structure
from ..fit import fingerprint, key
from ..poly_transfer import basis, estimate


def verify_teacher(root, data, stats):
    tr = data["train"]
    x, y = data["X"][tr], data["y"][tr].astype(float)
    fold = data["fold"]
    rec = c.read(root/"poly/teacher.npz")
    config = json.loads(rec["config"])
    if config["fingerprint"] != fingerprint(x, y, fold):
        raise ValueError(root)
    parts = []
    for i in range(5):
        d = c.read(root/f"poly/fold{i}.npz")
        np.testing.assert_array_equal(d["train"], np.flatnonzero(fold!=i))
        np.testing.assert_array_equal(d["valid"], np.flatnonzero(fold==i))
        parts.append(d)
    selection = estimate.select(parts,y,"P2")
    full = c.read(root/"poly/refit.npz")
    expected = estimate.freeze(full,basis.indices(),"P2",selection["selected"])
    for k in ("intercept","terms","beta","pip","candidate","group_pip"):
        np.testing.assert_array_equal(expected[k],rec[k])
    teacher = basis.Teacher.load(rec)
    comp = structure.Components(teacher)
    checks = c.read(root/"poly/components.npz")
    pred = teacher(checks["check_x"])
    np.testing.assert_allclose(pred,checks["check_y"],atol=1e-12)
    np.testing.assert_allclose(checks["check_components"].sum(1)+comp.intercept,pred,atol=1e-10)
    np.testing.assert_allclose(comp.energy.sum(),teacher.beta@teacher.beta,atol=1e-12)
    stats["max_recombination_error"].append(float(checks["reconstruction_error"]))
    with np.load(root/"scores/teacher.npz") as d:
        check_grid(d,root)
        err = abs(float(d["polynomial_exact_r2"]) - (1.-d["loss"].mean()/2.25))
        stats["max_teacher_integration_error"].append(err)
    return teacher


def check_grid(d,root):
    expected = evaluate.FORMAL_SEED if "formal" in root.parts else evaluate.DEV_SEED
    assert int(d["sobol_seed"]) == expected and int(d["points_each"]) == 16384
    assert d["loss"].shape == (8,) and d["a6"].shape == (8,2970)
    assert all(np.isfinite(d[k]).all() for k in ("loss","a","a6","test_pred"))


def verify(study, widths=None):
    chosen = prepare.choose()["choice"] if study=="development" else protocol.verify()["structure"]["choice"]
    if widths is None:
        widths = [20,64] if protocol.width_decision()["expand"] else [20]
    stats = defaultdict(list)
    counts = Counter()
    for case in c.cases(study):
        root = c.folder(case)
        data = c.read(root/"data.npz")
        teacher = verify_teacher(root, data, stats)
        counts["teachers"] += 1
        counts["constant"] += int(teacher.constant)
        if case[3]==100:
            large = c.read(c.folder((*case[:3],2000))/"data.npz")
            np.testing.assert_array_equal(data["test"], large["test"])
            np.testing.assert_array_equal(data["train"], large["train"][:100])
            for k in ("X","y","signal"):
                np.testing.assert_array_equal(data[k],large[k][:125])
        for width in widths:
            base = root / f"w{width}"
            streams, starts = set(), {}
            if not teacher.constant:
                rec = c.read(base/f"starts/{chosen}.npz")
                stats["max_projection_error"].append(rec.get("projection_error",0.))
                for typ in ("component","total"):
                    p = c.read(base/f"starts/{chosen}_{typ}.npz")
                    np.testing.assert_array_equal(p["initial"],rec["loc"])
                    assert p["losses"].shape==(100,) and np.isfinite(p["losses"]).all()
                    stats["max_merge_error"].append(p["merge_error"])
                    stats["max_solve_condition"].append(p["condition"])
            for method in run.methods(case,width):
                counts[f"w{width}_rows"] += 1
                folder = root / "scores" / f"w{width}"
                with np.load(folder/f"{method}.npz") as d, np.load(folder/f"{method}_start.npz") as init:
                    info = json.loads(str(d["info"]))
                    assert info["method"]==method and info["width"]==width
                    assert info["fallback"] == teacher.constant
                    if info["reused"]:
                        assert teacher.constant and method not in ("plain","old_cp")
                        counts[f"w{width}_reused"] += 1
                    check_grid(d,root)
                    check_grid(init,root)
                    np.testing.assert_array_equal(d["dyn_step"],[0,100,200,1000])
                    delta = (d["dyn_teacher_draw_mse"] - d["dyn_teacher_mean_mse"]
                             - d["dyn_predictive_variance"])
                    stats["max_variance_identity_error"].append(float(abs(delta).max()))
                    assert np.max(abs(delta))<1e-8
                    if method != "old_cp":
                        assert not d["auxiliary"].any()
                    target = json.loads(str(d["config"]))
                    np.testing.assert_equal(target["initial"],json.loads(str(init["config"]))["target"])
                    if info["reused"]:
                        with np.load(folder/"plain.npz") as ordinary:
                            np.testing.assert_array_equal(d["loss"],ordinary["loss"])
                        continue
                    counts[f"w{width}_fits"] += 1
                    with np.load(base/f"bnn/{method}.npz") as fit:
                        assert int(fit["steps"])==1000 and fit["trace"].shape==(1000,5)
                        assert np.isfinite(fit["trace"]).all()
                        assert fit["xi"].shape==(500,run.network.layout(width).dim)
                        assert target["target"] == fingerprint(fit["xi"])
                        assert target["initial"] == fingerprint(fit["early_xi"][0])
                        assert json.loads(str(fit["config"])) == target["fit"]
                        streams.add(tuple(str(fit[k]) for k in ("start_rng","end_rng","eps_hash","order_hash")))
                        starts[method] = (str(fit["init_hash"]),target["initial"])
                        if method.endswith("_hold"):
                            counts["protected"] += 1
                            assert starts[method]==starts[method[:-5]]
                            early = fit["early_xi"]
                            frozen = np.ones(early.shape[-1], dtype=bool)
                            for segment in run.training.blocks(run.network.layout(width))[0]:
                                frozen[segment] = False
                            np.testing.assert_array_equal(early[0][:,frozen], early[1][:,frozen])
                            assert float(fit["protected_diff"])==0 and float(fit["free_diff"])>0
                            assert min(fit["release_delta"])>0 and min(fit["release_grad"])>0
                            stats["min_free_change"].append(float(fit["free_diff"]))
                            stats["min_release_change"].append(float(min(fit["release_delta"])))
                        np.testing.assert_allclose(fit["group_pip"][-1,20:],d["hidden_pip"],atol=2e-7)
                        np.testing.assert_allclose(fit["path_density"],d["dyn_path_density"],atol=2e-7)
                        np.testing.assert_allclose(fit["no_path"],d["dyn_no_path"],atol=2e-7)
            if len(streams)!=1:
                raise ValueError(f"Unpaired RNG in {case} / {width}")
    values = {k:float((min if k.startswith("min_") else max)(v)) for k,v in stats.items()}
    print(study,dict(counts),values,flush=True)
    return dict(counts=counts,diagnostics=values)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("study",choices=["development","formal","all"])
    args=parser.parse_args()
    if args.study!="formal":
        verify("development")
    if args.study!="development":
        print("Protocol",key(protocol.verify()))
        verify("formal")
