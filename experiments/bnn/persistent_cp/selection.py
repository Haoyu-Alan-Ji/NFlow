"""Use development seeds only. Freeze a unique spec before either formal batch."""
import csv
from itertools import permutations
from statistics import mean

from . import base as b


def spec(pos, mode):
    return dict(zip(("ax", "a1", "a2", "mode"), (*pos, mode)))


ZERO = (0., 0., 0.)
BASE = spec(ZERO, "ordinary")
SEARCH = ("ordinary", "full")
HIDDEN = [(a, a) for a in (0., .1, .3, .5, .7, .9)]+list(permutations((.3, .5, .7), 2))
FIRST = [spec((0., a, c), m) for a, c in HIDDEN for m in b.MODES
         if m in SEARCH or (a == c and a in (0., .3, .5))]


def pos(s):
    return (s["ax"], s["a1"], s["a2"])


def same(r, s):
    return pos(r) == pos(s) and r["mode"] == s["mode"]


def rank(r, review=False):
    return (r["failures"], -r["r2"], r["fp"], -r["tpr"], r["hidden"],
            r["train_s"] if review else 0, r["order"])


def summarize(rows, candidates, seeds):
    out = []
    for i, s in enumerate(candidates):
        group = [r for r in rows if same(r, s)]
        assert sorted(r["seed"] for r in group) == list(seeds)
        assert all(r["dgp"] == "sine" and r["stage"] in ("screen", "review") for r in group)
        good = [r for r in group if r["status"] == "ok"]
        stats = {k: mean(r[k] for r in good) if good else None
                 for k in ("r2", "mse", "fp", "tpr", "h1", "h2", "hidden", "train_s")}
        out.append(dict(order=i, **s, n=len(group), failures=len(group)-len(good), **stats))
    return out


def top(rows, n):
    result = []
    for m in SEARCH:
        ranked = sorted((r for r in rows if r["mode"] == m and r["r2"] is not None), key=rank)
        if len(ranked) < n:
            raise ArithmeticError("Insufficient usable development candidates")
        result += ranked[:n]
    for r in rows:
        r["advanced"] = int(r in result)
    return list(dict.fromkeys(pos(r) for r in result))


def second(rows):
    keep = top(rows, 2)
    return [spec((x, a, c), m) for _, a, c in keep
            for x in (-.5, -.3, 0., .3, .5) for m in SEARCH]


def review(rows):
    keep = list(dict.fromkeys(top(rows, 1)+[ZERO]))
    return [spec(p, m) for p in keep for m in b.MODES]


def select(rows, reference_failure_checked=False):
    ref = next(r for r in rows if same(r, BASE))
    ok = [r for r in rows if not r["failures"]]
    if not ok:
        raise ArithmeticError("No stable candidate")
    if ref["failures"]:
        if not reference_failure_checked:
            raise ArithmeticError("Check the implementation before using the fallback rule")
        eligible = ok
        chosen = min(ok, key=rank)
        reason = "Reference failed after implementation check. Use the original development order."
    else:
        eligible = [r for r in ok if r["tpr"] >= ref["tpr"] and r["fp"] <= ref["fp"]]
        chosen = min(eligible, key=lambda r: rank(r, True))
        reason = "Maximum review signal R2 with no failure, TPR >= reference and FP <= reference."
        if chosen["r2"] <= ref["r2"]:
            chosen = ref
            reason = "No eligible improvement over the ordinary calibrated zero start."
    for r in rows:
        r.update(eligible=int(r in eligible), selected=int(r is chosen))
    return spec(pos(chosen), chosen["mode"]), reason


def formal(selected):
    options = [spec(pos(selected), m) for m in b.MODES]
    if BASE not in options:
        options.append(BASE)
    return options


def table(name, rows, fields=None):
    b.RESULTS.mkdir(parents=True, exist_ok=True)
    with (b.RESULTS/(name+".csv")).open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]), extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
