"""B2. Use independent training ELBO draws to rank fixed, equal-budget pools."""
import csv
from itertools import combinations
import json

import torch
import numpy as np

from Python.bnn.metrics import recovery
from Python.bnn.model import Decoder, Layout
from ..run import save
from . import study


POOLS = {family: ("replay", *(family+str(i) for i in range(1, 4)))
         for family in ("jitter", "restart")}
STARTS = tuple(dict.fromkeys(m for pool in POOLS.values() for m in pool))
SENSITIVITY = ("mc1", "mc2", "jitter_small", "jitter_large", "sd_small", "sd_large",
               "matched_moment", "in_shift", "hid_shift", "reorder", "clip10")
PROBE_SEED, PROBE_N, PROBE_DRAWS = 390731, 1024, 64


def rank_elbo(train_draws):
    """Input is 4 x draws, in frozen pool order. No test or truth arguments."""
    values = np.asarray(train_draws, dtype=float)
    if (values.ndim != 2 or len(values) != 4 or values.shape[1] < 2 or
            not np.isfinite(values).all()):
        raise ValueError("Require four starts and finite training ELBO draws")
    # Stable tie-break, reference first. Resample columns jointly because the
    # scoring stream and base normals are shared by all four fitted models.
    means = values.mean(1)
    a, b = np.argsort(-means, kind="stable")[:2]
    diff = values[a]-values[b]
    se = diff.std(ddof=1)/np.sqrt(diff.size)
    rng = np.random.default_rng(96071)
    counts = rng.multinomial(diff.size, np.full(diff.size, 1/diff.size), size=2000)
    retained = (np.argmax(counts @ values.T, axis=1) == a).mean()
    return dict(index=a, runner_up=b, gap=means[a]-means[b], gap_mcse=se,
                close=bool(means[a]-means[b] <= 1.96*se), mc_top_frequency=retained)


@torch.no_grad()
def probe_mean(decoder, x, draws):
    """Same independent population inputs and first 64 saved draws per start."""
    if len(draws) < PROBE_DRAWS:
        raise ValueError("Too few saved draws for probe")
    xi = torch.as_tensor(draws[:PROBE_DRAWS])
    return torch.cat([decoder(xb, xi).mean(0) for xb in x.split(128)]).numpy()


def distances(a, b):
    """Jaccard(empty,empty) is one; keep the union size for interpretation."""
    left, right = a["pip"] > .5, b["pip"] > .5
    union = (left | right).sum()
    def rms(x):
        return np.sqrt(np.mean(np.square(x, dtype=float)))
    return dict(probe_rmse=rms(a["probe"]-b["probe"]),
                pip_rmse=rms(a["pip"]-b["pip"]),
                coef_rmse=rms(a["projected_coef"][1:, 1]-b["projected_coef"][1:, 1]),
                union=union, jaccard=(left & right).sum()/union if union else 1.)


def _load(seed, method, data, probe, reference):
    row = study.load("sine", seed, method, skip=("grad", "history", "logq"))
    cfg = json.loads(row["config"])
    comparable = ("layout", "prior", "elbo_seed", "elbo_draws", "dgp")
    hashes = ("design_hash",)
    if method not in SENSITIVITY:
        comparable += ("model", "mc_seed")
        hashes += ("order_hash", "rng_hash")
    if reference is not None:
        old = json.loads(reference["config"])
        if (any(cfg[k] != old[k] for k in comparable)
                or any(row[k] != reference[k] for k in hashes)):
            raise ValueError(f"Unmatched training or scoring setup in {seed}, {method}")
    if (cfg["train"]["epochs"] != (8000 if method == "long" else 2000)
            or cfg["arm"].get("mode", "normal") != "normal"
            or len(row["elbo_samples"]) != cfg["elbo_draws"] or row["status"] != "ok"):
        raise ValueError(f"Ineligible fit {seed}, {method}")
    for idx in ("train_idx", "test_idx"):
        np.testing.assert_array_equal(data[idx], row[idx])
    decoder = Decoder(Layout(**cfg["layout"]), gate_scale=cfg["model"]["gate_scale"])
    row["probe"] = probe_mean(decoder, probe, row.pop("draws"))
    # elapsed seconds includes independent ELBO evaluation in new fits.
    # The reference replays 301-2000, so include the recorded original warmup.
    row["total_s"] = row["seconds"]+row.get("previous_seconds", 0.)
    return row


def _pool(seed, family, rows, data):
    members = POOLS[family]
    fits = [rows[m] for m in members]
    rank = rank_elbo([r["elbo_samples"] for r in fits])
    winner = members[rank.pop("index")]
    second = members[rank.pop("runner_up")]
    pred = np.mean([r["pred_full"] for r in fits], axis=0, dtype=float)
    signal = data["signal"][data["test_idx"]]
    ensemble = recovery(signal, pred)["r2"]
    base = fits[0]["test_r2"]
    scores = [r["test_r2"] for r in fits]
    chosen = rows[winner]
    long = rows.get("long", {})
    summary = dict(seed=seed, pool=family, base=base, random_mean=np.mean(scores),
                   random_min=min(scores), random_max=max(scores), winner=winner,
                   second=second, **rank, selected=chosen["test_r2"],
                   selected_delta=chosen["test_r2"]-base, ensemble=ensemble,
                   ensemble_delta=ensemble-base, long=long.get("test_r2", np.nan),
                   selected_tpr=chosen["tpr"], selected_fdp=chosen["fdp"],
                   selected_empty=chosen["diag_empty"][-1],
                   total_s=sum(r["total_s"] for r in fits),
                   rescore_s=sum(r["selection_seconds"] for r in fits),
                   long_s=long.get("total_s", np.nan))
    return summary, pred


def _write(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def summarize():
    """Report only complete matched pools. List missing fits explicitly."""
    x = np.random.default_rng(PROBE_SEED).uniform(-2.5, 2.5, (PROBE_N, 200)).astype(np.float32)
    probe = torch.from_numpy(x)
    singles, contrasts, pools, predictions = [], [], [], {}
    seeds = []
    for seed in study.FIVE:
        absent = [m for m in (*STARTS, "long") if not study.cached("sine", seed, m).is_file()]
        if absent:
            print(f"seed {seed} missing " + ", ".join(absent))
        if any(m in STARTS for m in absent):
            continue
        seeds.append(seed)
        data = study.shapes.generate(seed, "sine")
        rows = {}
        for method in (*STARTS, "long", *SENSITIVITY):
            if not study.cached("sine", seed, method).is_file():
                continue
            r = rows[method] = _load(seed, method, data, probe, rows.get("replay"))
            predictions[f"probe_{seed}_{method}"] = r["probe"]
            singles.append(dict(seed=seed, method=method, eligible=method in STARTS, total_s=r["total_s"],
                                rescore_s=r["selection_seconds"],
                                no_path=r["diag_empty"][-1], all_selected=r["n_selected"] == 200,
                                empty_selected=r["n_selected"] == 0,
                                **{k:r[k] for k in ("train_r2", "test_r2", "test_mse",
                                   "train_elbo", "elbo_se", "n_selected", "tpr", "fdp",
                                   "exact", "pred_sd", "near_constant", "D_pred", "L_pred",
                                   "D_mae", "L_mae", "outside")}))
        for a, b in combinations(rows, 2):
            contrasts.append(dict(seed=seed, left=a, right=b, **distances(rows[a], rows[b])))
        predictions[f"test_idx_{seed}"] = data["test_idx"]
        for family in POOLS:
            summary, pred = _pool(seed, family, rows, data)
            predictions[f"ensemble_{seed}_{family}"] = pred
            pools.append(summary)
    if not seeds:
        raise FileNotFoundError("No complete shared baseline + 3 jitters + 3 restarts")
    _write(study.BASE/"multistart_singles.csv", singles)
    _write(study.BASE/"multistart_distances.csv", contrasts)
    _write(study.RESULT/"multistart.csv", pools)
    save(study.BASE/"multistart_predictions.npz", probe_seed=PROBE_SEED, probe_x=x,
         probe_draws=PROBE_DRAWS, **predictions)
    plot(seeds, singles, pools)
    print(f"{len(seeds)} data seeds, {len(singles)} individual fits including long runs")
    for family in POOLS:
        members = [p for p in pools if p["pool"] == family]
        print(family, {k:round(np.mean([p[k] for p in members]), 5)
                       for k in ("base","random_mean","selected","ensemble","total_s","rescore_s")})


def plot(seeds, singles, pools):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    colors = dict(zip(study.FIVE, ("#127374", "#3658a7", "#ce6432", "#a04470", "#789633")))
    fig, ax = plt.subplots(2, 2, figsize=(13, 7.4), gridspec_kw={"width_ratios": [1.2, 1]})
    fig.subplots_adjust(left=.07, right=.98, bottom=.17, top=.82, wspace=.18, hspace=.47)
    fig.text(.055, .93, "Five sine interactions  /  Initial states and equal-budget choices",
             size=18, weight="bold", color="#1f3143")
    fig.text(.055, .885, "200 inputs, unknown support. Each start runs 2,000 updates. "
             "Each four-start pool shares the baseline. Long runs use 8,000 updates.", size=10)
    handles = [Line2D([], [], label=str(s), color=colors[s], lw=3) for s in seeds]
    handles += [Line2D([], [], label=label, marker=mk, ls="", color="#354354")
                for mk, label in (("X", "Prediction SD < 0.0001"), ("s", "All 200 selected"),
                                  ("o", "Other"), ("_", "Seed mean"))]
    handles[-1].set_markersize(14)
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(.5,.055), fontsize=9)
    fig.text(.5, .032, "Random = expected score over one uniform start. "
             "ELBO = best independent training score (512 draws). "
             "Average = mean prediction over four starts.", ha="center", size=9, color="#475567")
    for a in ax.flat:
        a.spines[["left","top","right"]].set_visible(False)
        a.spines["bottom"].set_color("#c7d0d7")
        a.tick_params(length=0, pad=6, labelsize=9)
        a.grid(axis="y", color="#dce3e7", linewidth=.7)
        a.set_axisbelow(True)
        a.axhline(0, color="#8c9da9", lw=.9)
    for a, metric, title in zip(ax[:,0], ("test_r2","no_path"),
                                 ("Single starts · test signal R²", "No input–output path · fraction of 500 draws")):
        a.set_title(title, loc="left", weight="bold", pad=9, size=11)
        for i, name in enumerate(STARTS):
            values = [r for r in singles if r["method"] == name]
            for r in values:
                s = r["seed"]
                marker = "X" if r["near_constant"] else "s" if r["all_selected"] else "o"
                a.scatter(i+(s-563)*.095, r[metric], color=colors[s], marker=marker, s=36, zorder=3)
            a.scatter(i, np.mean([r[metric] for r in values]), color="#151e25", s=145,
                      marker="_", linewidths=1.8, zorder=4)
        a.set_xticks(range(len(STARTS)), ["Base", "Jitter 1", "Jitter 2", "Jitter 3",
                                          "Restart 1", "Restart 2", "Restart 3"])
        a.set_xlim(-.5, 6.5)
        a.axvline(3.5, color="#c7d0d7", ls="--", lw=.8)
    ax[1,0].set_ylim(-.055,1.055)
    for a, family in zip(ax[:,1], POOLS):
        a.set_title("Base + 3 "+family+"s · test signal R²", loc="left", weight="bold", pad=9, size=11)
        members = [p for p in pools if p["pool"] == family]
        cols = ["base","random_mean","selected","ensemble","long"]
        if not all(np.isfinite(p["long"]) for p in members):
            cols.pop()
        scores = np.array([[p[k] for k in cols] for p in members])
        for p, y in zip(members, scores):
            s = p["seed"]
            a.plot(np.arange(len(y))+(s-563)*.035, y, "o-", color=colors[s], ms=4.4, lw=1., alpha=.9)
        a.scatter(range(len(cols)), scores.mean(0), marker="_", s=200, color="#151e25",
                  linewidths=1.8, zorder=4)
        a.set_xticks(range(len(cols)), ["Base","Random","ELBO","Average","Long"][:len(cols)])
    axes = [ax[0,0], *ax[:,1]]
    limits = [a.get_ylim() for a in axes]
    for a in axes:
        a.set_ylim(min(l for l,_ in limits), max(h for _,h in limits))
    study.FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(study.FIG/"multistart.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    summarize()
