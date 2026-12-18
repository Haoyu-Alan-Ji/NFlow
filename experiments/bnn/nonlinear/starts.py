"""Paired ReLU starts, fit-time training-only screen and plain MLP controls.

Column indices in this module are zero based. A screened start knows the number
of pairs; it does not know the support and it never corrects repeated columns.
"""
import time

import torch
import numpy as np


def screen_pairs(X_train, y_train):
    """Rank all unordered pairs by training between-cell SS, keeping five."""
    def numpy(a):
        return a.detach().cpu().numpy() if torch.is_tensor(a) else np.asarray(a)

    x = numpy(X_train)
    y = numpy(y_train).astype(float)
    if x.ndim != 2 or x.shape[1] < 4 or y.shape != (len(x),) or not len(y):
        raise ValueError("Expected a training matrix with >=4 columns and vector response")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite training data")
    # Ten equal bins over [-2.5, 2.5]. Include the upper endpoint.
    bins = np.clip(np.floor(2*x.T.astype(float) + 5), 0, 9).astype(np.int32, order="C")
    i, j = np.triu_indices(x.shape[1], 1)
    ss = np.empty(len(i))
    yc = y - y.mean()
    for s in range(0, len(i), 64):
        batch = slice(s, s + 64)
        cell = 10*bins[i[batch]] + bins[j[batch]]
        cell += (100*np.arange(len(cell), dtype=np.int32))[:, None]
        n = np.bincount(cell.ravel(), minlength=len(cell)*100)
        sums = np.bincount(cell.ravel(), np.tile(yc, len(cell)), minlength=len(n))
        ss[batch] = (sums**2 / np.maximum(n, 1)).reshape(-1, 100).sum(1)
    top = np.argsort(-ss, kind="stable")[:5]
    return np.column_stack((i[top], j[top]))


def _canonical(pairs):
    a = np.sort(np.asarray(pairs, dtype=int), axis=1)
    if a.shape != (5, 2) or (a[:, 0] == a[:, 1]).any() or len(np.unique(a, axis=0)) != 5:
        raise ValueError("Expected five distinct pairs")
    return a[np.lexsort((a[:, 1], a[:, 0]))]


def _mismatch(pairs, rng, partial=False):
    """Preserve endpoint multiplicity even when the screen returns a star.

    Enumerate pairings of ten shuffled endpoints (at most 945 leaves). Use
    the first maximizing changed pairs, or exactly two swaps for partial.
    """
    def pairings(values):
        if not values:
            yield []
        else:
            for k in range(1, len(values)):
                if values[0] == values[k]:
                    continue
                pair = tuple(sorted((values[0], values[k])))
                for other in pairings(values[1:k]+values[k+1:]):
                    if pair not in other:
                        yield [pair, *other]

    original = set(map(tuple, pairs))
    best = pairs
    maximum = 0
    for candidate in pairings(rng.permutation(pairs.ravel()).tolist()):
        count = len(original.difference(candidate))
        if partial and count != 2:
            continue
        if count > maximum:
            maximum, best = count, candidate
            if partial or count == len(original):
                break
    return _canonical(best)


def _matrices(p, pairs, width=20):
    """Output-by-input matrices used in Layout. sklearn stores their transposes."""
    if width < 20 or np.min(pairs) < 0 or np.max(pairs) >= p:
        raise ValueError("Invalid input indices or insufficient hidden width")
    w1, w2 = np.zeros((width, p)), np.zeros((width, width))
    b2 = np.zeros(width)
    for k, (x, y) in enumerate(pairs):
        block = slice(4*k, 4*k+4)
        w1[block, [x, y]] = [[1, 1], [-1, -1], [1, -1], [-1, 1]]
        w2[block, block] = np.kron(np.eye(2), np.ones((2, 2)))
        b2[block] = [-.5, -2.5, -.5, -2.5]
    return ((w1, np.zeros(width)), (w2, b2), (np.zeros((1, width)), np.zeros(1)))


@torch.no_grad()
def _probe(model, seed, pairs, scales):
    """Check a Slab center via an independent formula, then its actual q draws."""
    loc = model.q0.loc
    n = model.layout.J
    x = model.X[:64]
    gen = torch.Generator(device=x.device).manual_seed(seed + 510007)
    eps = torch.randn(128, len(loc), device=x.device, dtype=x.dtype, generator=gen)
    z = loc + eps*model.q0.raw_log_scale.clamp(-5., 2.).exp()
    xi = model.flow(z)
    out = model.decoder(x, xi, force_all_on=True)
    center = model.decoder(x, loc[None], force_all_on=True)[0]
    result = dict(probe_seed=seed+510007, probe_draws=len(z), probe_rows=len(x),
                  flow_max_abs=float((xi-z).abs().max()),
                  q_slab_mean_rmse=float((xi[:, :n].mean(0)-loc[:n]).square().mean().sqrt()),
                  q_slab_var=float(xi[:, :n].var(0).mean()),
                  q_fn_mean_rmse=float((out.mean(0)-center).square().mean().sqrt()),
                  q_fn_var=float(out.var(0).mean()))
    if pairs is not None:
        # Exercise the actual decoder with a nonzero test head as well, so
        # a transposed hidden weight cannot hide behind a zero output layer.
        a, b = x[:, pairs[:, 0]], x[:, pairs[:, 1]]
        h1 = torch.stack((a+b, -a-b, a-b, b-a), dim=-1).flatten(1).relu()
        h2 = (torch.stack(((a+b).abs(), (a-b).abs()), dim=-1).flatten(1)
              .repeat_interleave(2, dim=1) - x.new_tensor([.5, 2.5]*10)).relu()
        head = loc.clone()
        head[model.layout.blocks[2][0]][:20] = x.new_tensor(np.linspace(-.3, .3, 20))
        check = model.decoder(x, head[None], force_all_on=True)[0]
        h = x
        err = []
        for layer, ref in enumerate((h1*scales, h2)):
            w, bias = model.layout.blocks[layer]
            h = (h @ loc[w].reshape(len(loc[bias]), -1).T + loc[bias]).relu()
            err.append(float((h[:, :20]-ref).abs().max()))
        err.extend((float(center.abs().max()), float((check-h2 @ head[model.layout.blocks[2][0]][:20]).abs().max())))
        if max(err) > 2.e-5:
            raise ValueError(f"Slab center disagrees with paired ReLU construction: {err}")
        result["decoder_max_abs"] = err
    return result


@torch.no_grad()
def initialize_blocks(model, kind, seed, *, ranked=None, truth=None):
    """Change only q0.loc[:J]. Call once after the original model initialization.

    estimated/estimated_wrong/partial/matched/screen_random use only training
    rows. Only correct/wrong/random_block use the ten oracle input indices.
    At width 40 the extra units retain zero centers and trainable dispersion.
    """
    p, h1, h2, o = model.layout.widths
    if h1 != h2 or h1 < 20 or o != 1:
        raise ValueError("Requires two equal-width hidden layers (>=20) and scalar output")
    rng = np.random.default_rng(seed+510006)
    loc = model.q0.loc
    info = dict(block_seed=seed+510006, screen_seconds=0., screen_pairs=[], screen_columns=[])
    if kind in ("estimated", "estimated_wrong", "partial", "matched", "screen_random"):
        if ranked is None:
            tic = time.perf_counter()
            ranked = screen_pairs(model.X, model.y)
            info["screen_seconds"] = time.perf_counter()-tic
        pairs = _canonical(ranked)
        info["screen_pairs"] = np.asarray(ranked).tolist()
        info["screen_columns"] = np.unique(pairs).tolist()
        if kind in ("estimated_wrong", "partial"):
            pairs = _mismatch(pairs, rng, partial=kind == "partial")
    elif kind in ("correct", "wrong", "random_block"):
        pairs = _canonical(np.arange(10).reshape(5, 2) if truth is None else truth)
        if kind == "wrong":
            pairs = np.roll(pairs.ravel(), -1).reshape(5, 2)
    else:
        raise ValueError(f"Unknown slab start {kind!r}")

    w1 = loc[model.layout.blocks[0][0]].view(h1, p)
    scales = loc.new_ones(20)
    if kind == "screen_random":
        # Same baseline random centers on the candidate columns, zero W1
        # centers elsewhere. Every coordinate remains trainable.
        w1[:, np.setdiff1d(np.arange(p), pairs)] = 0.
        pairs = None
    else:
        matrices = _matrices(p, pairs, h1)
        if kind == "random_block":
            # Dense random orientation on the known ten columns with the
            # same center row norms as the paired construction.
            a = rng.normal(size=(20, 10))
            matrices[0][0][:20, pairs.ravel()] = np.sqrt(2)*a/np.linalg.norm(a, axis=1, keepdims=True)
            pairs = None
        if kind == "matched":
            # Match baseline Var_X(W1 X) row by row. ReLU homogeneity
            # preserves the knots when W2 columns are divided by these factors.
            scales = w1[:20].norm(dim=1)/np.sqrt(2)
            if (scales <= 0).any():
                raise ValueError("Cannot match zero baseline row norm")
            a = scales.cpu().numpy()
            matrices[0][0][:20] *= a[:, None]
            matrices[1][0][:, :20] /= a[None]
        for (w, b), (weights, bias) in zip(model.layout.blocks, matrices):
            loc[w].copy_(loc.new_tensor(weights.ravel()))
            loc[b].copy_(loc.new_tensor(bias))
    info["pairs"] = pairs.tolist() if pairs is not None else []
    info.update(_probe(model, seed, pairs, scales))
    return info


def _plain_cases(data, ranked):
    """Yield case, design, noisy target, signal to score, and paired center."""
    from ..homogeneous import design

    x, t = data["X"], data["T"]
    y, f = data["y"], data["signal"]
    nodes, w = np.polynomial.legendre.leggauss(design.ORDER)
    points, mass = design.quadrature()
    for name, values, inputs, grid, weights in (
            ("x", x[:, 0].astype(float), x[:, :1], nodes*design.HALF_WIDTH, w/2),
            ("xy", t[:, 0], x[:, :2], points, mass)):
        funcs = {"sin": np.sin, "cos": np.cos}
        if name == "xy":
            funcs.update(sin2=lambda a: np.sin(a)**2, cos2=lambda a: np.cos(a)**2)
        for label, func in funcs.items():
            h = func(grid)
            mean = h @ weights
            sd = np.sqrt((h-mean)**2 @ weights)
            target = (design.TARGET_SD*(func(values)-mean)/sd).astype(np.float32)
            noisy = (target+data["noise"]).astype(np.float32)
            yield f"{label}_{name}", inputs, noisy, target, None
            if name == "xy" and label == "sin":
                yield "sin_xy_noise8", x[:, :10], noisy, target, None
    # Same y and same contribution as the five-pair problem. The other four
    # interactions are present in the response and invisible to this MLP.
    first = design.SCALE*design.shape(t[:, 0], "sine")
    yield "first_in_five", x[:, :2], y, first, None
    product = (design.SCALE*data["L"].sum(1)).astype(np.float32)
    yield "product_ten", x[:, :10], (product+data["noise"]).astype(np.float32), product, None
    yield "sine_all", x, y, f, None
    yield "sine_products", t.astype(np.float32), y, f, None
    yield "sine_random", x[:, :10], y, f, None
    yield "sine_wrong", x[:, :10], y, f, np.roll(np.arange(10), -1).reshape(5, 2)
    yield "sine_correct", x[:, :10], y, f, np.arange(10).reshape(5, 2)
    columns = np.unique(ranked)
    indices = np.searchsorted(columns, _canonical(ranked)).astype(int)
    yield "sine_estimated", x[:, columns], y, f, indices


def _plain_fit(data, case, params):
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.neural_network import MLPRegressor
    from Python.bnn.metrics import recovery

    name, x, y, signal, pairs = case

    class PairedMLP(MLPRegressor):
        def _initialize(self, y, layer_units, dtype):
            super()._initialize(y, layer_units, dtype)
            for i, (w, b) in enumerate(_matrices(layer_units[0], pairs)):
                self.coefs_[i][:] = w.T
                self.intercepts_[i][:] = b

    tr, te = data["train_idx"], data["test_idx"]
    model = (MLPRegressor if pairs is None else PairedMLP)(**params)
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Stochastic Optimizer: Maximum iterations",
                                ConvergenceWarning)
        model.fit(x[tr], y[tr])
    seconds = time.perf_counter()-start
    if model.n_iter_ != params["max_iter"] or not np.isfinite(model.loss_curve_).all():
        raise FloatingPointError(f"Invalid MLP trajectory for {name}")
    pred = model.predict(x)
    return dict(name=name, seconds=seconds, trace=np.asarray(model.loss_curve_),
                prediction=pred, signal=signal, y=y, train_idx=tr, test_idx=te,
                train_r2=recovery(signal[tr], pred[tr])["r2"],
                test_r2=recovery(signal[te], pred[te])["r2"],
                coefs=np.concatenate([a.ravel() for a in model.coefs_+model.intercepts_]))


def main():
    import argparse
    import csv
    import hashlib
    import json
    from pathlib import Path
    import sklearn
    from threadpoolctl import threadpool_limits
    from ..fit import ROOT, fingerprint, software, key
    from ..homogeneous import design
    from ..run import DATA, read, save

    parser = argparse.ArgumentParser(description="Two-seed, full-budget plain MLP controls")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    runtime = software("cpu")
    runtime.update(sklearn=sklearn.__version__, blas_threads=1)
    for path in map(Path, (__file__, design.__file__)):
        runtime["source_sha256"][path.resolve().relative_to(ROOT).as_posix()] = hashlib.sha256(
            path.read_bytes()).hexdigest()
    plan = []
    for seed in (561, 562):
        data = design.generate(seed, "sine")
        tr = data["train_idx"]
        params = dict(hidden_layer_sizes=(20, 20), activation="relu", alpha=0., solver="adam",
                      batch_size=len(tr), learning_rate_init=.0003, max_iter=2000,
                      random_state=100200+seed, shuffle=False, tol=0., n_iter_no_change=2001)
        config = dict(seed=seed, noise_seed=seed+777777, split_seed=seed+123456,
                      runtime=runtime, model=params, timing="wall seconds for fit only",
                      dgp=design.spec("sine"), single="population centered, SD=1.5",
                      first_in_five="first component target, five-term training response",
                      screen="training 10x10 bins, top 5 by SS, ties by ascending column IDs")
        base = DATA/"nonlinear"/"plain"/str(seed)/key(config)[:20]
        if (base/"screen.npz").exists():
            screen = read(base/"screen.npz")
        else:
            tic = time.perf_counter()
            ranked = screen_pairs(data["X"][tr], data["y"][tr])
            screen = dict(ranked=ranked, seconds=time.perf_counter()-tic)
            if not (args.check or args.summary):
                save(base/"screen.npz", **screen, config=json.dumps(config, sort_keys=True))
        seen = {}
        for case in _plain_cases(data, screen["ranked"]):
            name, x, y, signal, pairs = case
            digest = fingerprint(x, y, signal, pairs if pairs is not None else np.array([]))
            owner = seen.setdefault(digest, name)
            path = base/f"{owner}.npz"
            cfg = dict(**config, task=owner, fingerprint=digest,
                       pairs=None if pairs is None else pairs.tolist(), n_columns=x.shape[1])
            plan.append((seed, case, data, path, cfg, screen))
    unique = {job[3] for job in plan}
    pending = sum(not path.exists() for path in unique)
    print(f"MLP: {len(plan)} comparisons, {len(plan)-len(unique)} equivalent, "
          f"{len(unique)-pending} cached, {pending} new fits", flush=True)
    if args.check:
        return
    rows, done = [], 0
    with threadpool_limits(limits=1, user_api="blas"):
        for seed, case, data, path, cfg, screen in plan:
            spec = json.dumps(cfg, sort_keys=True)
            if path.exists():
                result = read(path)
                if result["config"] != spec:
                    raise ValueError(f"Incompatible MLP cache: {path}")
            elif args.summary:
                raise FileNotFoundError(path)
            else:
                result = _plain_fit(data, case, cfg["model"])
                save(path, **result, config=spec)
                done += 1
                if done == 1:
                    print(f"First fit {result['seconds']:.2f}s, estimated "
                          f"{(pending-1)*result['seconds']:.0f}s remaining", flush=True)
            print(f"{seed} {case[0]} R2={result['test_r2']:.5f}", flush=True)
            hit = sum(a%2 == 0 and b == a+1 and b < 10 for a, b in screen["ranked"])
            estimated = case[0] == "sine_estimated"
            rows.append(dict(seed=seed, condition=case[0], inputs=cfg["n_columns"],
                             train_r2=result["train_r2"], test_r2=result["test_r2"],
                             seconds=result["seconds"], fit=cfg["task"],
                             screen_pairs_correct=hit if estimated else "",
                             screen_seconds=screen["seconds"] if estimated else ""))
    table = ROOT/"results/bnn/nonlinear/plain.csv"
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"MLP: {done} completed, {pending-done} outstanding")


if __name__ == "__main__":
    main()
