"""Fixed development grid. Choose repeats on A only, compare configurations on B."""
import math
from statistics import median

STAGES = ("s1", "s2", "s3")
GRID = dict(mlp=[[20, 20], [40, 40], [48, 48], [40, 40, 40]], made=[64, 128, 256],
            G1=[5, 20000], G2=[5, 50, 500, 5000, 10000, 20000, 40000, 80076],
            warmup=[200, 225, 250], lr=[2e-5, 5e-5, 1e-4, 2e-4, 3e-4, 4e-4],
            base_lr=3e-4, base_warmup=200)
RULE = dict(datasets=5, reps=4, min_coverage=3, within_seed=["-q_a", "rep"],
            order=["-best_r2", "-tied_common_r2", "best_fn", "best_fp",
                   "best_hidden_open", "train_s", "order"],
            fallback="max positive coverage within branch before score",
            fixed_reference="retain G=5 for each surviving depth even if no A success",
            missing_b="retain A outcome, never drop a selected repeat or rank an incomplete score")


def name(cfg):
    widths = "x".join(map(str, cfg["mlp"]))
    return (f"MLP{widths}_MADE{cfg['made']}_G{cfg['G']:g}"
            f"_W{cfg['warmup']}_lr{cfg['lr']:g}")


def configs(stage, decisions):
    """Return the logical grid, including exact prior-stage aliases."""
    if stage == "s1":
        cells = [dict(mlp=list(mlp), made=made, G=g, lr=GRID["base_lr"],
                      warmup=GRID["base_warmup"]) for mlp in GRID["mlp"]
                 for made in GRID["made"] for g in GRID["G1"]]
    elif stage == "s2":
        cells = [dict(b["config"], G=g) for b in decisions["s1"]["selected"] for g in GRID["G2"]]
    elif stage == "s3":
        cells = [dict(b["config"], lr=lr, warmup=w) for b in decisions["s2"]["selected"]
                 for w in GRID["warmup"] for lr in GRID["lr"]]
    else:
        raise ValueError(f"Unknown stage {stage}")
    grid = {name(cfg): cfg for cfg in cells}
    if len(grid) != len(cells):
        raise ValueError("Duplicate methods within stage")
    return grid


def finite(x):
    return isinstance(x, (float, int)) and math.isfinite(x)


def average(values):
    values = list(values)
    if values and all(finite(v) for v in values):
        return math.fsum(values) / len(values)
    return None


def groups(stage, rows, decisions):
    """Fail closed if a stage is incomplete. Scientific failures are complete rows."""
    grid = configs(stage, decisions)
    blocks = {method: [] for method in grid}
    keys, seeds = set(), set()
    for r in rows:
        method = r["method"]
        if r["stage"] != stage or method not in grid or any(
                r[k] != v for k, v in grid[method].items()):
            raise ValueError(f"Unknown configuration {stage}/{method}")
        if type(r["success"]) is not bool or not r["key"] or r["key"] in keys:
            raise ValueError(f"Repeated fit or missing outcome {r['key']}")
        keys.add(r["key"])
        seeds.add(r["seed"])
        if r["success"]:
            if not finite(r.get("q_a")) or r["q_a"] <= 0:
                raise ValueError(f"Missing or nonpositive A score {r['key']}")
            if "a_sse" in r and "a_baseline" in r:
                if (not finite(r["a_baseline"]) or r["a_baseline"] <= 0
                        or not finite(r["a_sse"]) or not math.isclose(
                            1-r["a_sse"]/r["a_baseline"], r["q_a"], abs_tol=1e-13)):
                    raise ValueError(f"Inconsistent A score {r['key']}")
            if not r.get("b_error") and not finite(r.get("r2")):
                raise ValueError(f"Missing B score {r['key']}")
            if any(not finite(r.get(k)) for k in ("fn", "fp", "hidden_open")):
                raise ValueError(f"Missing selection summary {r['key']}")
        blocks[method].append(r)
    if grid and len(seeds) != RULE["datasets"]:
        raise ValueError(f"Expected five paired data sets in {stage}")
    units = [(seed, rep) for seed in sorted(seeds) for rep in range(1, RULE["reps"]+1)]
    for method, block in blocks.items():
        block.sort(key=lambda r: (r["seed"], r["rep"]))
        if [(r["seed"], r["rep"]) for r in block] != units:
            raise ValueError(f"Missing or duplicate paired units {stage}/{method}")
    return blocks


def best_of_four(block):
    """B and selection metrics are intentionally not consulted, including on an A tie."""
    chosen = {}
    for r in block:
        if r["success"]:
            old = chosen.get(r["seed"])
            if old is None or (r["q_a"], -r["rep"]) > (old["q_a"], -old["rep"]):
                chosen[r["seed"]] = r
    return chosen


def summarize(stage, method, cfg, block, order):
    ok = [r for r in block if r["success"]]
    best = best_of_four(block)
    scores = [None if r.get("b_error") else r["r2"] for r in best.values()]
    score = average(scores)
    return dict(stage=stage, method=method, **cfg, depth=len(cfg["mlp"]), order=order,
                n=len(ok), planned=len(block), coverage=len(best),
                b_error_n=sum(bool(r.get("b_error")) for r in block),
                success_r2=average(None if r.get("b_error") else r["r2"] for r in ok),
                best_r2=score, best_median=median(scores) if finite(score) else None,
                best_fn=average(r["fn"] for r in best.values()),
                best_fp=average(r["fp"] for r in best.values()),
                best_hidden_open=average(r["hidden_open"] for r in best.values()),
                train_s=average(r.get("train_s") for r in block),
                best_by_seed=[dict(seed=s, rep=r["rep"], q_a=r["q_a"],
                                   r2=None if r.get("b_error") else r["r2"]) for s, r in best.items()])


def _priority(row):
    if row["best_r2"] is None:
        return (2, 0, 0)
    if row["coverage"] < RULE["min_coverage"]:
        return (1, -row["coverage"], -row["best_r2"])
    return (0, 0, -row["best_r2"])


def ranked(pool):
    """Resolve exact score ties on the intersection of the tied candidates' datasets."""
    buckets = {}
    for row in pool:
        buckets.setdefault(_priority(row), []).append(row)
    ordered = []
    for priority, tied in sorted(buckets.items()):
        values = [{r["seed"]: r["r2"] for r in row["best_by_seed"]} for row in tied]
        shared = sorted(set.intersection(*map(set, values))) if len(tied)>1 and priority[0]<2 else []
        scored = [dict(row, tied_seeds=shared, tied_common_r2=average(data[s] for s in shared))
                  for row, data in zip(tied, values)]

        def tie_key(r):
            return (-(r["tied_common_r2"] or 0.),
                    *(r[k] if finite(r[k]) else math.inf
                      for k in ("best_fn", "best_fp", "best_hidden_open", "train_s", "order")))

        ordered.extend(sorted(scored, key=tie_key))
    return [dict(r, rank=i) for i, r in enumerate(ordered, 1)]


def _entry(row, label, grid, fixed=False):
    limited = row["coverage"] < RULE["min_coverage"] or row["best_r2"] is None
    reason = ("按计划保留 G=5 基准" if fixed else
              "覆盖不足，先比较覆盖数，证据有限" if limited else "按 Best-of-4 与同分规则入选")
    return dict(label=label, method=row["method"], config=grid[row["method"]], n=row["n"],
                coverage=row["coverage"], best_r2=row["best_r2"], limited=limited,
                reason=reason, tied_seeds=row["tied_seeds"], tied_common_r2=row["tied_common_r2"])


def select(stage, rows, decisions):
    blocks = groups(stage, rows, decisions)
    grid = configs(stage, decisions)
    summaries = [summarize(stage, m, grid[m], block, order)
                 for order, (m, block) in enumerate(blocks.items())]
    selected, blocked = [], []
    result = dict(stage=stage, selected=selected, blocked=blocked, ranking=ranked(summaries))

    def winner(pool, label):
        order = ranked(pool)
        if not order or order[0]["best_r2"] is None:
            cause = "没有通过 A 的训练" if not any(r["coverage"] for r in pool) else "入选重复缺失 B 评分"
            blocked.append(label+"无法选优，"+cause)
            return None
        return _entry(order[0], label, grid)

    for depth in (2, 3):
        branch = [r for r in summaries if r["depth"] == depth]
        label = f"{depth} 层 MLP"
        if not branch:
            blocked.append(label+"上游无可用代表，本阶段跳过")
            continue
        if stage == "s1":
            # Compare the two G values within each MLP/MADE capacity first.
            capacities = {}
            for r in branch:
                capacities.setdefault((tuple(r["mlp"]), r["made"]), []).append(r)
            winners = [ranked(pair)[0] for pair in capacities.values()]
            result.setdefault("capacity_representatives", []).extend(
                r["method"] for r in winners if r["best_r2"] is not None)
            entry = winner(winners, label)
        elif stage == "s2":
            fixed = next(r for r in branch if r["G"] == 5)
            selected.append(_entry(ranked([fixed])[0], label+"基准", grid, fixed=True))
            entry = winner([r for r in branch if r["G"] != 5], label+"非基准裁剪")
        else:
            entry = winner(branch, label)
        if entry:
            selected.append(entry)
    if stage == "s3":
        result["overall"] = winner(summaries, "第三阶段后续独立确认候选")
    return result
