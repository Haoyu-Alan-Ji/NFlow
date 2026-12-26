"""Predeclared DSS-LVR design and selectors. No test outcomes enter recipe selection."""
import math

DEVELOPMENT = ("s1", "s2", "s3", "s4")
EVALUATION = ("confirm", "transfer")
NETWORKS = ("uniform", "boundary", "multi", "nade")
BRANCHES = ("uniform", "alternative")
ANCHOR = dict(network="uniform", gate_type="smooth_step", gate_scale=2.78642,
              mc=256, c=2., G=5., warmup=300, reset=False)
REQU = dict(gate_type="normalized_requ", gate_scale=1.)
ORIGINAL = dict(ANCHOR, **REQU, mc=32)
WIDTHS = (2.25, 2.56467, 2.78642, 2.96113, 3.)
RULE = dict(min_success=8, min_datasets=5, anchor_slack=2, formal_slack=5,
            order=["-r2", "fn", "fp", "path_density", "train_s", "order"],
            # The formal coverage flag is descriptive and plays no part in the selector.
            low_coverage_datasets=5, bootstrap=5000, bootstrap_seed=615052)


def configs(stage, decisions):
    """Logical order is also the final tie-break. Actual training is keyed by cfg and unit."""
    if stage == "s1":
        return dict(anchor=ANCHOR.copy(), mc128=dict(ANCHOR, mc=128),
                    mc32=dict(ANCHOR, mc=32), original=ORIGINAL.copy())
    result = {}
    if stage == "s2":
        for network in NETWORKS:
            for warm, reset in [(0, False), (200, False), (200, True),
                                (300, False), (300, True), (2000, False)]:
                name = f"{network}_{warm}_" + ("reset" if reset else "keep")
                result[name] = dict(ANCHOR, network=network, warmup=warm, reset=reset)
    elif stage == "s3":
        g90 = float(decisions["s1"]["g90"])
        if not math.isfinite(g90) or g90 < 0:
            raise ValueError("Invalid pooled gradient cutoff")
        for branch in BRANCHES:
            base = decisions["s2"]["branches"][branch]["config"]
            for c in (1., 2., 3.):
                for label, g in (("g5", 5.), ("g90", g90), ("none", None)):
                    # G90=5 leaves two aliases for a single fit, never extra repetitions.
                    result[f"{branch}_c{c:g}_{label}"] = dict(base, c=c, G=g)
    elif stage == "s4":
        for branch in BRANCHES:
            base = decisions["s3"]["branches"][branch]["config"]
            for mc in (128, 256):
                result[f"{branch}_m{mc}_requ"] = dict(base, mc=mc, **REQU)
                for width in WIDTHS:
                    name = f"{branch}_m{mc}_s{width:g}".replace(".", "p")
                    result[name] = dict(base, mc=mc, gate_type="smooth_step", gate_scale=width)
    elif stage in EVALUATION:
        chosen = decisions["s4"]["selected"]["config"]
        if chosen["gate_type"] != "smooth_step" or chosen["gate_scale"] not in WIDTHS:
            raise ValueError("The locked recipe must include one Smooth Step width")
        return dict(old_requ=ORIGINAL.copy(),
                    old_smooth=dict(ORIGINAL, gate_type="smooth_step", gate_scale=chosen["gate_scale"]),
                    new_requ=dict(chosen, **REQU), new_smooth=chosen.copy())
    else:
        raise ValueError(f"Unknown stage {stage}")
    return result


def unit(row):
    return int(row["seed"]), int(row["rep"])


def valid_number(value):
    return value is not None and math.isfinite(value)


def mean(values):
    values = list(values)
    if not values or not all(map(valid_number, values)):
        return None
    return math.fsum(values)/len(values)


def groups(stage, rows, decisions):
    """Check all methods, readouts, datasets and both replicates before using any outcome."""
    recipes = configs(stage, decisions)
    groups = {(name, read): [] for name, cfg in recipes.items()
              for read in (("natural", "open") if cfg["warmup"] == 2000 else ("natural",))}
    for r in rows:
        if r["stage"] != stage:
            raise ValueError(f"Unexpected row from {r['stage']} in {stage}")
        key = r["method"], r.get("readout", "natural")
        if key not in groups:
            raise ValueError(f"Unexpected method/readout {key}")
        if any(k not in r or r[k] != v for k, v in recipes[key[0]].items()):
            raise ValueError(f"Configuration mismatch {stage}/{key}")
        if r.get("success") not in (True, False):
            raise ValueError(f"Missing scientific outcome {key}/{unit(r)}")
        if r["success"]:
            if any(not valid_number(r.get(m)) for m in ("r2", "mse")) and not r.get("b_error"):
                raise ValueError(f"Unexplained missing B score {stage}/{key}/{unit(r)}")
            if stage in DEVELOPMENT and r.get("b_error"):
                raise ValueError(f"Check the B scoring anomaly before selecting {stage}/{key}/{unit(r)}")
            if not all(valid_number(r.get(k)) for k in ("fp", "fn", "path_density")):
                raise ValueError(f"Missing selection diagnostics {stage}/{key}/{unit(r)}")
        groups[key].append(r)
    ids = {unit(r)[0] for r in rows}
    if len(ids) != (8 if stage in DEVELOPMENT else 20):
        raise ValueError(f"Incomplete dataset grid in {stage}")
    grid = sorted((seed, i) for seed in ids for i in (1, 2))
    for k, block in groups.items():
        block.sort(key=unit)
        if [unit(r) for r in block] != grid:
            raise ValueError(f"Missing, duplicate or unpaired units in {stage}/{k}")
    return groups


def _order(r):
    def finite_or_last(value):
        return math.inf if value is None else value
    return (math.inf if r["r2"] is None else -r["r2"], r["fn"] if r["fn"] is not None else math.inf,
            finite_or_last(r["fp"]), finite_or_last(r["path_density"]), finite_or_last(r["train_s"]), r["order"])


def _rank(stage, name, read, block, reference, cfg, order):
    ok = [r for r in block if r["success"]]
    ref = {unit(r): r for r in reference}
    if set(ref) != {unit(r) for r in block} or len(ref) != 16:
        raise ValueError("Anchor units do not match development seeds")
    ref_n = sum(int(r["success"]) for r in reference)
    common = [r for r in ok if ref[unit(r)]["success"]]
    ndata = len({r["seed"] for r in ok})
    reasons = []
    if len(ok) < RULE["min_success"]:
        reasons.append("成功少于 8 次")
    if ndata < RULE["min_datasets"]:
        reasons.append("成功数据集少于 5 份")
    if len(ok) < ref_n-RULE["anchor_slack"]:
        reasons.append("成功数比固定锚点少超过 2 次")
    if cfg["warmup"] == 2000:
        reasons.append("全程全开对照")
    if stage == "s4" and cfg["gate_type"] != "smooth_step":
        reasons.append("换门对照")
    row = dict(stage=stage, method=name, readout=read, **cfg, order=order,
               n=len(ok), planned=len(block), datasets=ndata, anchor_n=ref_n,
               eligible=not reasons, reason="、".join(reasons),
               branch="uniform" if cfg["network"] == "uniform" else "alternative",
               common_n=len(common), common_datasets=len({r["seed"] for r in common}),
               common_delta_r2=mean(r["r2"]-ref[unit(r)]["r2"] for r in common),
               train_s=mean(r.get("train_s") for r in block))
    for key in ("r2", "fn", "fp", "path_density"):
        row[key] = mean(r[key] for r in ok)
    return row


def _winner(ranked, recipes, branch=None):
    row = next((r for r in ranked if r["eligible"] and (branch is None or r["branch"] == branch)), None)
    if row is None:
        cfg = dict(ANCHOR, network="boundary" if branch == "alternative" else "uniform")
        return dict(method=None, fallback=True, config=cfg,
                    reason="无合格候选，使用预设参考，仅作诊断")
    return dict(method=row["method"], fallback=False, config=recipes[row["method"]],
                reason="通过可比性条件，按成功条件 R² 和预定平局规则排序")


def select(stage, rows, decisions):
    """Accept only the verified development table from this stage and earlier frozen decisions."""
    if stage not in DEVELOPMENT:
        raise ValueError("Formal results are never used for development selection")
    recipes = configs(stage, decisions)
    blocks = groups(stage, rows, decisions)
    if stage == "s1":
        ref = [{k: r.get(k) for k in ("seed", "rep", "success", "r2")} for r in blocks["anchor", "natural"]]
    else:
        ref = decisions["s1"]["anchor_units"]
    ranked = [_rank(stage, name, read, block, ref, recipes[name], i)
              for i, ((name, read), block) in enumerate(blocks.items())]
    ranked.sort(key=_order)
    for i, row in enumerate(ranked, start=1):
        row["rank"] = i
    result = dict(stage=stage, ranking=ranked)
    if stage == "s1":
        result.update(anchor_units=ref, reason="以 256 抽开发锚点继续，128 抽在第四阶段复核")
    elif stage in ("s2", "s3"):
        result["branches"] = {b: _winner(ranked, recipes, b) for b in BRANCHES}
        if stage == "s3":
            result["g90_duplicates_default"] = decisions["s1"]["g90"] == 5.
    else:
        result["selected"] = _winner(ranked, recipes)
    return result
