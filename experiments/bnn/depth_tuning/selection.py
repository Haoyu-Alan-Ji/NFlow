"""Pure stage planning with no path to B, true support, or confirmation feedback."""
import math
from collections import defaultdict

from . import design as d


def _number(value):
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


def _mean(values):
    return math.fsum(values) / len(values) if values and None not in values else None


def _complete(row):
    return row["steps"] == row["endpoint"] and not row["numeric_failure"]


def _start(row):
    mse, q, sd = (_number(row.get(k)) for k in ("mse_a", "q_a", "a_sd"))
    scorable = _complete(row) and mse is not None
    valid = scorable and q is not None and q > 0 and sd is not None and sd >= .0001
    return dict(key=d.key(row), r=row["r"], run_seed=row["run_seed"], steps=row["steps"],
                numeric_failure=row["numeric_failure"], mse_a=mse, q_a=q, a_sd=sd,
                a_r2=_number(row.get("a_r2")), scorable=scorable, a_valid=valid)


def choose(rows):
    """Choose by unrounded MSE only, even when every prediction is near-constant."""
    groups = defaultdict(list)
    for row in rows:
        group = tuple(row[k] for k in ("scenario", "config_id", "endpoint", "data_seed", "cohort"))
        groups[group].append(_start(row))
    decisions = []
    for group, starts in sorted(groups.items()):
        scene, cid, endpoint, seed, cohort = group
        starts.sort(key=lambda s: s["r"])
        if [s["r"] for s in starts] != list(range(5)) or any(
                s["run_seed"] != seed + s["r"] for s in starts):
            raise ValueError(f"Missing, duplicate or misaligned starts for {group}")
        win = min((s for s in starts if s["scorable"]),
                  key=lambda s: (s["mse_a"], s["r"]), default={})
        decisions.append(dict(scenario=scene, config_id=cid, cohort=cohort,
                              data_seed=seed, endpoint=endpoint, r=win.get("r"),
                              run_seed=win.get("run_seed"), mse_a=win.get("mse_a"),
                              q_a=win.get("q_a"), a_valid=win.get("a_valid", False),
                              reason="" if win else "no_scorable_start", starts=starts))
    return decisions


def _summary(cfg, endpoint, block):
    choices = choose(block)
    if tuple(c["data_seed"] for c in choices) != d.DEV:
        raise ValueError("Development ranking requires all three data sets")
    scored = [c for c in choices if c["r"] is not None]
    return dict(scenario=cfg["scenario"], depth=len(cfg["hidden"]), config_id=cfg["id"],
                endpoint=endpoint, data_n=len(choices), planned=len(block), coverage=len(scored),
                valid_winners=sum(c["a_valid"] for c in scored),
                mean_q_a=_mean([c["q_a"] for c in scored]),
                q_n=sum(c["q_a"] is not None for c in scored),
                valid_starts=sum(s["a_valid"] for c in choices for s in c["starts"]),
                latent_dim=d.latent_dim(cfg), made=cfg["made"])


def priority(s):
    q = s["mean_q_a"]
    return (-s["coverage"], -s["valid_winners"], -q if q is not None else math.inf,
            -s["valid_starts"], s["endpoint"], s["latent_dim"], s["made"], s["config_id"])


def low_rate(cfg):
    return cfg["policy"] in ("made", "fixed") and cfg["lr"] <= 5e-5


def _length(score, block):
    """First average five starts per data set, then average the three data sets."""
    end = score["endpoint"]
    steps = (end * 3 // 4, end * 7 // 8, end)
    fields = ("train_mse", "a_mse")
    by_seed = defaultdict(list)
    for row in block:
        probes = [p for p in row["probes"] if p["step"] in steps]
        data = {p["step"]: p for p in probes}
        if len(probes) != len(data):
            raise ValueError(f"Repeated probe for {d.key(row)}")
        by_seed[row["data_seed"]].append(data)
    points = []
    for step in steps:
        values = []
        for seed in d.DEV:
            starts = by_seed[seed]
            values.append(dict(data_seed=seed, **{
                k: _mean([_number(p.get(step, {}).get(k)) for p in starts]) for k in fields}))
        points.append(dict(step=step, by_seed=values, **{
            k: _mean([v[k] for v in values]) for k in fields}))
    first, last = points[0], points[-1]
    complete = sum(_complete(row) for row in block)
    n_down = sum(a["a_mse"] is not None and b["a_mse"] is not None and b["a_mse"] < a["a_mse"]
                 for a, b in zip(first["by_seed"], last["by_seed"]))
    if complete < 15:
        reason = "incomplete_training"
    elif any(p[k] is None for p in points for k in fields):
        reason = "incomplete_probes"
    elif not all(last[k] < first[k] for k in fields):
        reason = "both_means_must_decrease"
    elif n_down < 2:
        reason = "fewer_than_two_datasets_improved"
    elif not score["coverage"]:
        reason = "no_scorable_start"
    else:
        reason = ""
    return dict(scenario=score["scenario"], depth=score["depth"], config_id=score["config_id"],
                endpoint=end, rank=score["rank"], complete=complete, planned=len(block),
                a_decreased_n=n_down, points=points, eligible=not reason, promoted=False, reason=reason)


def _ref(cfg, label, endpoint=2000, cohort="dev"):
    return dict(scenario=cfg["scenario"], config_id=cfg["id"], config=cfg, label=label,
                depth=len(cfg["hidden"]), endpoint=endpoint, cohort=cohort)


def _branch(item):
    return item["scenario"], item["depth"]


def _freeze(cfgs, common, extended):
    """Record all primary, prefix, longer, and transfer roles before accessing confirmation."""
    frozen = []
    for scene in (d.HIGH, d.OSC):
        for label, hidden in zip(("reference", "matched2", "matched3"), d.NETWORKS[:3]):
            frozen.append(_ref(d.config(scene, hidden), label, cohort="confirm"))
        for depth in (2, 3):
            base = common.get((scene, depth))
            longer = extended.get((scene, depth))
            if base:
                frozen.append(_ref(cfgs[base["config_id"]], f"best{depth}", cohort="confirm"))
                if longer and priority(longer) < priority(base):
                    cfg = cfgs[longer["config_id"]]
                    frozen.extend([_ref(cfg, f"prefix{depth}", cohort="confirm"),
                                   _ref(cfg, f"long{depth}", longer["endpoint"], "confirm")])
    for w in (10, 25, 50, 225):
        frozen.append(_ref(d.config(d.SCALE, warmup=w), f"short_W{w}", 300, "short"))
    frozen.append(_ref(d.config(d.SCALE), "transfer_reference", cohort="transfer"))
    top = min((s for s in common.values() if s["scenario"] == d.HIGH), key=priority, default=None)
    if top:
        cfg = cfgs[top["config_id"]]
        jitter = .05 if cfg["jitter"] == .05 else d.corrected_jitter(d.P[d.SCALE])
        physical = d.change(cfg, scenario=d.SCALE, jitter=jitter)
        frozen.append(dict(_ref(physical, "transfer_winner", cohort="transfer"),
                           source_config_id=cfg["id"]))
    return frozen


def _expand(refs, previous):
    tasks = {}
    n = 0
    for ref in refs:
        for seed in d.SEEDS[ref["cohort"]]:
            for r in range(5):
                t = d.task(ref["config"], seed, r, ref["endpoint"], ref["cohort"])
                n += 1
                key = d.key(t)
                other = previous.get(key, tasks.get(key))
                if other is None:
                    tasks[key] = t
                elif t != other:
                    raise ValueError(f"Key collision {key}")
    return tasks, dict(logical=n, unique=len(tasks), reused=n-len(tasks),
                       continuations=sum(t["endpoint"] > 2000 for t in tasks.values()))


def plan(stage, rows):
    """Reconstruct every predecessor from its exact completed keys. No saved winner is trusted."""
    if stage not in d.STAGES:
        raise ValueError(f"Unknown stage {stage}")
    seen, submitted, blocks, configs = {}, {}, defaultdict(list), {}
    for row in rows:
        k = d.key(row)
        if k in seen:
            raise ValueError(f"Repeated result {k}")
        seen[k] = row

    ranking, length, blocked, frozen = [], [], [], []
    pools = {}

    def winners(scope, refs, allow_empty=False):
        result = {}
        # One score per physical config and endpoint, regardless of logical reuse.
        candidates = {(ref["config_id"], ref["endpoint"]): ref for ref in refs}
        for branch in d.BRANCHES:
            scores = [_summary(ref["config"], ref["endpoint"], blocks[pair])
                      for pair, ref in candidates.items() if _branch(ref) == branch]
            scores.sort(key=priority)
            for i, score in enumerate(scores, 1):
                score.update(scope=scope, rank=i, candidates=len(scores))
            ranking.extend(scores)
            if scores and scores[0]["coverage"]:
                result[branch] = scores[0]
            elif scores or not allow_empty:
                blocked.append(dict(scope=scope, scenario=branch[0], depth=branch[1],
                                    reason="no_scorable_start" if scores else "no_upstream_candidate"))
        return result

    def extensions(scope, end):
        refs, promoted = [], set()
        for score in ranking:
            if score["scope"] != scope:
                continue
            cid = score["config_id"]
            if low_rate(configs[cid]):
                item = _length(score, blocks[cid, end])
                if item["eligible"] and _branch(score) not in promoted:
                    item["promoted"] = True
                    promoted.add(_branch(score))
                    refs.append(_ref(configs[cid], f"extend_{end}", 2 * end))
                length.append(item)
        return refs

    for current in d.STAGES:
        if current == "s1":
            refs = [_ref(cfg, "screen") for cfg in d.s1()]
        elif current in ("s2a", "s2b"):
            prior, variants = ("s1", d.s2a) if current == "s2a" else ("s2a", d.s2b)
            top = winners(prior, pools[prior])
            refs = [dict(_ref(cfg, current), source_config_id=s["config_id"])
                    for s in top.values() for cfg in variants(configs[s["config_id"]])]
        elif current == "ext4":
            common = winners("common", pools["s1"] + pools["s2a"] + pools["s2b"])
            refs = extensions("common", 2000)
        elif current == "ext8":
            winners("ext4", pools["ext4"], allow_empty=True)
            refs = extensions("ext4", 4000)
        elif current == "confirm":
            extended = winners("long", pools["ext4"] + pools["ext8"], allow_empty=True)
            frozen = _freeze(configs, common, extended)
            refs = [r for r in frozen if r["cohort"] == "confirm" and r["endpoint"] == 2000]
        elif current == "long":
            refs = [r for r in frozen if r["endpoint"] > 2000]
        elif current == "transfer":
            refs = [r for r in frozen if r["cohort"] in ("short", "transfer")]
        else:
            refs = []
        tasks, counts = _expand(refs, submitted)
        if current == stage:
            if seen.keys() != submitted.keys():
                raise ValueError("Unexpected results outside completed stages")
            return dict(stage=stage, tasks=list(tasks.values()), refs=refs, counts=counts,
                        ranking=ranking, length=length, blocked=blocked, frozen=frozen)

        pools[current] = refs
        submitted.update(tasks)
        for k, task in tasks.items():
            row = seen.get(k)
            if row is None or any(row.get(f) != v for f, v in task.items()):
                raise ValueError(f"Missing or mismatched {current} result {k}")
            if (not isinstance(row["numeric_failure"], str) or not 0 <= row["steps"] <= task["endpoint"]
                    or (row["steps"] != task["endpoint"] and not row["numeric_failure"])):
                raise ValueError(f"Unresolved training interruption {k}")
            if task["cohort"] == "dev":
                configs[task["config_id"]] = task["config"]
                blocks[task["config_id"], task["endpoint"]].append(row)
