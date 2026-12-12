"""Compare saved checkpoints from the frozen seed-400 RAT trajectories."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from threadpoolctl import threadpool_limits

from test.AAAI.camera_ready_hpc.score import evaluate
from test.AAAI.unified_camera_ready.score import read_reference


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/ratflow"
PILOT = DATA / "unified_camera_ready"
WORK = DATA / "unified_revision/first_eight"
OUT = ROOT / "results/ratflow/unified_revision"
SEED = 400


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def score_draws(setting, epoch, posterior, data, ref):
    with np.load(posterior, allow_pickle=False) as z:
        b, a = z["B"], z["A"].astype(bool)
        pip = z["pip"] if "pip" in z else z["PIP"]
    task = dict(setting=setting, method="rat", seed=SEED)
    scores, _, _, _, counts = evaluate(task, data, b, a, pip, ref)
    active = np.flatnonzero(data["beta_true"])
    w1 = np.median([wasserstein_distance(b[:, j], ref[:, j]) for j in active])
    return dict(scores, epoch=epoch, marginal_W1=w1, valid_pairs=counts["valid_pairs"],
                valid_marginals=counts["valid_marginals"])


def archived():
    prior = pd.read_csv(DATA / "final_10seed/local_artifact_index.csv")
    formal = pd.read_csv(ROOT / "results/ratflow/final_10seed/local/per_seed_scores.csv")
    formal = formal[formal.seed.eq(SEED) & formal.method.eq("rat")].set_index("setting")
    history = pd.read_csv(ROOT / "results/ratflow/unified_camera_ready/per_seed_scores.csv")
    history = history[history.method.eq("rat")].set_index("setting")
    rows = []
    for s in prior[prior.seed.eq(SEED)].itertuples():
        name = s.setting
        case = read(PILOT / f"inputs/{name}/case.json")
        data_path, ref_path = ROOT / case["data"], ROOT / case["reference"]
        assert sha(data_path) == formal.loc[name, "data_sha256"] == history.loc[name, "data_sha256"]
        assert sha(ref_path) == formal.loc[name, "reference_sha256"] == history.loc[name, "reference_sha256"]
        with np.load(data_path, allow_pickle=False) as z:
            data = dict(z)
        ref = read_reference(ref_path, case["p"])
        full = ROOT / history.loc[name, "run_path"]
        old = (ROOT / s.rat_fit).parent
        tr = pd.read_csv(full / "trajectory.csv")
        prefix = pd.read_csv(old / "trajectory.csv")
        np.testing.assert_array_equal(tr[prefix.columns].iloc[:len(prefix)], prefix)
        assert len(tr) == 800
        for run, source, prev in [(old, "original short-budget selection", formal.loc[name]),
                                   (full, "original full-budget selection", history.loc[name])]:
            fit = read(run / "fit.json")
            epoch = int(fit["selected_epoch"])
            posterior = run / "posterior.npz"
            result = score_draws(name, epoch, posterior, data, ref)
            for k in ("pairwise_SKL","marginal_SKL","TPR","FPR","support_size"):
                np.testing.assert_allclose(result[k], prev[k])
            rows.append(dict(result, source=source, terminal_epoch=800, full_fit_seconds=history.loc[name, "fit_seconds"],
                             checkpoint_id=fit["selected_checkpoint"], data_sha256=case["data_sha256"],
                             reference_sha256=case["reference_sha256"], generation_seconds=fit["generation_seconds"],
                             weights=(run/"selected.pt").relative_to(ROOT).as_posix(),
                             posterior=posterior.relative_to(ROOT).as_posix(), posterior_sha256=sha(posterior)))
    WORK.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(WORK / "archived_checkpoints.csv", index=False)


def summarize(scored):
    prior = pd.read_csv(WORK / "archived_checkpoints.csv")
    prior = prior[prior.source.eq("original short-budget selection")].set_index("setting")
    records = []
    for setting, frame in scored.groupby("setting", sort=False):
        eligible = frame[(frame.valid_pairs == 10) & (frame.valid_marginals == 10)]
        if eligible.empty:
            raise ValueError(f"No comparable checkpoint for {setting}")
        best = eligible.sort_values(["pairwise_SKL", "marginal_SKL", "epoch"]).iloc[0]
        end = frame[frame.epoch.eq(800)]
        terminal = end.iloc[0] if len(end) else {}
        gen = best.generation_seconds
        old = prior.loc[setting]
        if best.epoch == 800:
            reason = "Epoch 800 has the lowest Pairwise SKL among evaluated checkpoints."
        elif len(end):
            reason = (f"Minimum Pairwise SKL at epoch {int(best.epoch)} "
                      f"({best.pairwise_SKL:.4f}); epoch 800 gives {terminal['pairwise_SKL']:.4f}.")
        elif best.epoch == frame.epoch.min():
            reason = "Earlier saved checkpoint has lower Pairwise SKL than the later saved checkpoint. Terminal weights unavailable."
        else:
            reason = "Later saved checkpoint improves Pairwise SKL over the short-budget selection. Terminal weights unavailable."
        records.append(dict(setting=setting, seed=SEED, selected_epoch=best.epoch, selected_checkpoint=best.checkpoint_id,
                    terminal_epoch=800, terminal_posterior_available=bool(len(end)),
                    evaluated_checkpoints=frame.epoch.nunique(), comparable_checkpoints=eligible.epoch.nunique(),
                    short_epoch=int(old.epoch), short_pairwise_SKL=old.pairwise_SKL, short_marginal_SKL=old.marginal_SKL,
                    pairwise_SKL=best.pairwise_SKL,
                    marginal_SKL=best.marginal_SKL, marginal_W1=best.marginal_W1,
                    terminal_pairwise_SKL=terminal.get("pairwise_SKL", np.nan),
                    terminal_marginal_SKL=terminal.get("marginal_SKL", np.nan),
                    terminal_marginal_W1=terminal.get("marginal_W1", np.nan),
                    TPR=best.TPR,FPR=best.FPR,AUROC=best.AUROC,AUPRC=best.AUPRC,support_size=best.support_size,
                    test_MSE=best.get("test_MSE",np.nan), test_NLL=best.get("test_NLL",np.nan),
                    PIP_RMSE=best.PIP_RMSE, Brier=best.Brier,
                    fit_seconds=best.full_fit_seconds,generation_seconds=gen,total_seconds=best.full_fit_seconds+gen,
                    selected_weights=best.weights, selected_posterior=best.posterior,
                    terminal_posterior=terminal.get("posterior",""), terminal_weights=terminal.get("weights",""),
                    data_sha256=best.data_sha256, reference_sha256=best.reference_sha256, reason=reason))
    OUT.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(records).to_csv(OUT / "first_eight_selected.csv", index=False)


def score_captured(setting):
    folder = WORK / setting
    captured = pd.read_csv(folder/"capture.csv")
    partial = folder/"trajectory_scores.partial.csv"
    known = pd.read_csv(WORK/"archived_checkpoints.csv")
    known = known[known.setting.eq(setting)]
    if partial.exists():
        known = pd.concat([known,pd.read_csv(partial)])
    known = known.drop_duplicates("posterior_sha256",keep="last").set_index("posterior_sha256")
    case = read(PILOT / f"inputs/{setting}/case.json")
    with np.load(ROOT / case["data"],allow_pickle=False) as z:
        data = dict(z)
    reference = read_reference(ROOT / case["reference"],case["p"])
    rows = []
    for entry in captured.to_dict("records"):
        path = ROOT / entry["posterior"]
        if sha(path) != entry["posterior_sha256"]:
            raise ValueError(f"Posterior changed: {path}")
        if entry["posterior_sha256"] in known.index:
            stats = known.loc[entry["posterior_sha256"]].to_dict()
        else:
            stats = score_draws(setting,entry["epoch"],path,data,reference)
        rows.append(dict(entry,**{k:v for k,v in stats.items() if k not in entry}))
        if len(rows)%10==0 or len(rows)==len(captured):
            temp=partial.with_suffix(".tmp")
            pd.DataFrame(rows).to_csv(temp,index=False)
            temp.replace(partial)
    partial.replace(folder/"trajectory_scores.csv")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-captured",metavar="SETTING")
    parser.add_argument("--collect-captured",action="store_true")
    args=parser.parse_args()
    with threadpool_limits(1):
        if args.score_captured:
            score_captured(args.score_captured)
        elif args.collect_captured:
            settings = read(ROOT/"test/AAAI/final_10seed/settings.json")
            frames = []
            for s in settings:
                frame = pd.read_csv(WORK/s/"trajectory_scores.csv")
                original = PILOT/"runs"/s/"seed_400/rat"
                config = read(original/"fit.json")["config"]
                history = pd.read_csv(original/"checkpoints.csv")
                expected = history.loc[history.epoch >= config["checkpoint_min_epoch"],"epoch"]
                np.testing.assert_array_equal(frame.epoch,expected)
                assert not frame.epoch.duplicated().any() and frame.epoch.iloc[-1] == 800
                assert frame.draws.eq(5000).all() and frame.setting.eq(s).all()
                frame["source"] = frame["source"].fillna("exact replay")
                frame["terminal_epoch"] = 800
                frames.append(frame)
            all_scores = pd.concat(frames, ignore_index=True)
            summarize(all_scores)
            selected = pd.read_csv(OUT/"first_eight_selected.csv").set_index("setting").selected_epoch
            all_scores["selected"] = all_scores.epoch.eq(all_scores.setting.map(selected))
            all_scores["terminal"] = all_scores.epoch.eq(800)
            all_scores.to_csv(OUT/"first_eight_checkpoint_scores.csv", index=False)
        else:
            archived()
            summarize(pd.read_csv(WORK / "archived_checkpoints.csv"))
