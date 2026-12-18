"""Population geometry of the paired DGPs. Run as a module to tabulate and plot."""
import csv
from functools import lru_cache
from math import log, sqrt
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from .. import design as original
from ..homogeneous import design as old


ROOT = Path(__file__).resolve().parents[3]
A = old.HALF_WIDTH
B = A**2
SIGMA = old.SIGMA_T
LEGACY = ("old_product_sine", "old_product_cosine", "old_sine_sq", "old_cosine_sq", "old_sine")
CURVE = (*old.MAIN, *(old.spec(a)["name"] for a in old.EXTRA))
MATCHED = ("half_inc", "half_turn", "tanh_inc", "tanh_turn", "steep", "sign")
MARGINAL = ("linear", "quadratic")
ADDED = (*MATCHED, *MARGINAL)
ALL = (*LEGACY, *CURVE, *ADDED, "transfer")
_H = dict(sine=np.sin, half=lambda t: np.sin(.5*t), transfer=lambda t: np.sin(.7*t),
          tanh=lambda t: np.tanh(2*t), steep=lambda t: np.tanh(8*t), sign=np.sign)


def nodes(order):
    """GL rule on each sign separately, with probability weights."""
    n, w = np.polynomial.legendre.leggauss(order)
    return np.r_[n-1, n+1]*(A/2), np.tile(w, 2)/4


@lru_cache(None)
def moments(h, order=96):
    x, w = nodes(order)
    t, mass = np.outer(x, x), np.outer(w, w)
    z = _H[h](t)
    b = float(np.sum(mass*t*z) / SIGMA**2)
    return b, sqrt(np.sum(mass*(z-b*t)**2)), sqrt(np.sum(mass*z*z))


def fraction(h):
    b, _, sd = moments(h)
    return (b*SIGMA/sd)**2


ALPHA_STAR = fraction("half")


def spec(name):
    """D always points to +h after removing its projection onto T."""
    if name in CURVE or not isinstance(name, str):
        level = float(name[6:]) if isinstance(name, str) and name.startswith("alpha_") else name
        return dict(old.spec(level), h="sine", eta=1, m=0.)
    if name not in (*ADDED, "transfer"):
        raise ValueError(f"Unsupported training shape {name!r}")
    h = "sine" if name in MARGINAL else name.split("_")[0]
    alpha = fraction(h) if name == "transfer" else old.SINE_ALPHA if name in MARGINAL else ALPHA_STAR
    b, d, sd = (old.B, old.D_SD, old.SINE_SD) if h == "sine" else moments(h)
    return dict(name=name, h=h, alpha=alpha, eta=-1 if name in ("half_inc", "tanh_turn") else 1,
                m=.4 if name in MARGINAL else 0., b=b, d=d, h_sd=sd, sigma_T=SIGMA,
                scaling="fixed population", quadrature=96, split_at_zero=h != "sine",
                pair_scale=old.SCALE, pair_share=1/old.PAIRS, population_var=old.TARGET_SD**2)


def univariate(name, x):
    if name == "linear":
        return x / (A/sqrt(3))
    if name == "quadratic":
        return (x**2 - B/3) / (B*sqrt(1/5 - 1/9))
    raise ValueError(name)


def _legacy(t, i):
    return (t+np.sin(t), t+np.cos(t), np.sin(t)**2, np.cos(t)**2, np.sin(t))[i]


def _weights(cfg):
    return sqrt(cfg["alpha"]), cfg["eta"]*sqrt(1-cfg["alpha"]-cfg["m"])


def interaction(name, t):
    """T-dependent part. For historical shapes, retain their intrinsic main effects."""
    t = np.asarray(t, dtype=float)
    if name in LEGACY:
        i = LEGACY.index(name)
        return (_legacy(t, i)-original.MU[i])/sqrt(original.V[i])
    cfg = spec(name)
    l, d = _weights(cfg)
    return l*t/SIGMA + d*(_H[cfg["h"]](t) - cfg["b"]*t)/cfg["d"]


def evaluate(name, x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    z = interaction(name, x*y)
    if name in MARGINAL:
        z = z + sqrt(spec(name)["m"]/2)*(univariate(name, x)+univariate(name, y))
    return z


def generate(seed, name):
    """Reuse X, noise, split, dtype and the existing seven datasets exactly."""
    cfg = spec(name)
    if cfg["name"] in CURVE or not isinstance(name, str):
        return old.generate(seed, cfg["name"] if cfg["name"] in old.MAIN else cfg["alpha"])
    data = old.generate(seed, "sine")
    t = data["T"]
    D = (_H[cfg["h"]](t)-cfg["b"]*t)/cfg["d"]
    l, d = _weights(cfg)
    z = l*data["L"] + d*D
    if cfg["m"]:
        u = univariate(name, data["X"][:, :old.ACTIVE].astype(float))
        H = (u[:, ::2]+u[:, 1::2])/sqrt(2)
        data.update(U=u, H=H)
        z += sqrt(cfg["m"])*H
    parts = old.SCALE*z
    cov = np.cov(parts, rowvar=False, ddof=0)
    signal = parts.sum(axis=1).astype(np.float32)
    data.update(name=cfg["name"], alpha=cfg["alpha"], D=D, signal=signal,
                y=(signal+data["noise"]).astype(np.float32), component_mean=parts.mean(axis=0),
                component_var=cov.diagonal().copy(), cov_term=2*np.triu(cov, k=1).sum(),
                signal_mean=signal.mean(dtype=float), signal_var=signal.var(dtype=float))
    return data


def derivatives(name, t):
    """Classical derivatives of the T component away from jumps."""
    if name in LEGACY:
        i = LEGACY.index(name)
        s = sqrt(original.V[i])
        first = (1+np.cos(t), 1-np.sin(t), np.sin(2*t), -np.sin(2*t), np.cos(t))[i]
        second = (-np.sin(t), -np.cos(t), 2*np.cos(2*t), -2*np.cos(2*t), -np.sin(t))[i]
        return first/s, second/s
    cfg = spec(name)
    h = cfg["h"]
    if h in ("tanh", "steep"):
        k = 2 if h == "tanh" else 8
        q = _H[h](t)
        first = k*(1-q*q)
        second = -2*k*first*q
    elif h == "sign":
        first = second = np.zeros_like(t)
    else:
        k = dict(sine=1, half=.5, transfer=.7)[h]
        first, second = k*np.cos(k*t), -k*k*np.sin(k*t)
    l, d = _weights(cfg)
    return l/SIGMA + d*(first-cfg["b"])/cfg["d"], d*second/cfg["d"]


TANH_TURN = brentq(lambda t: derivatives("tanh_turn", t)[0], 0., 1.)


def abs_cdf(u):
    return 0. if u == 0 else (u/B)*(1+log(B/u))


TAIL = brentq(lambda t: abs_cdf(t)-.95, 0., B)


def _turns(name, rho):
    # Only sign changes count. Isolated flat tangents (T + sin T) are not turns.
    grid = np.linspace(-B, B, 4098)
    first = derivatives(name, grid)[0]
    roots = [brentq(lambda z: derivatives(name, z)[0], grid[i], grid[i+1])
             for i in np.flatnonzero(first[1:]*first[:-1] < 0)]
    ends = np.r_[-B, roots, B]
    cdf = np.array([.5+.5*np.sign(t)*abs_cdf(abs(t)) for t in ends])
    masses = np.diff(cdf)
    changes = np.diff(interaction(name, ends))
    pos, neg = masses[changes > 0].sum(), masses[changes < 0].sum()
    opposite = -np.sign(rho)*changes
    return dict(turns=len(roots), turns_at="|".join(f"{t:.12g}" for t in roots),
                positive_mass=pos, negative_mass=neg, flat_mass=masses[changes == 0].sum(),
                reverse_mass=(neg if rho > 0 else pos) if rho else None,
                max_reversal=opposite.max(initial=0) if rho else None,
                max_drop=(-changes).max(initial=0), max_rise=changes.max(initial=0),
                jump=2*_weights(spec(name))[1]/spec(name)["d"] if name == "sign" else 0.,
                smooth="piecewise analytic" if name == "sign" else "analytic")


def _tail(name, order):
    # Four sign quadrants. In the positive quadrant y runs from TAIL/x to A.
    n, w = np.polynomial.legendre.leggauss(order)
    def interval(c):
        return c+(A-c)*(n+1)/2, (A-c)*w/(4*A)
    x, wx = interval(TAIL/A)
    y, wy = interval(TAIL/x[:, None])
    p = wx[:, None]*wy
    return sum(np.sum(p*evaluate(name, i*x[:, None], j*y)**2) for i in (-1, 1) for j in (-1, 1))


def conditional(name, x, order=96):
    y, w = nodes(order)
    z = evaluate(name, np.asarray(x)[:, None], y)
    return z @ w, (z*z) @ w


def properties(name, order=96):
    """All amplitudes and derivative magnitudes use the population-standardized g."""
    x, w = nodes(order)
    t, mass = np.outer(x, x), np.outer(w, w)
    z = evaluate(name, x[:, None], x)
    mu = np.sum(mass*z)
    z -= mu
    var = np.sum(mass*z*z)
    rho = np.sum(mass*t*z)/(SIGMA*sqrt(var))
    rho = 0. if abs(rho) < 1e-12 else np.clip(rho, -1., 1.)
    m1, m2 = w @ (z @ w)**2 / var, w @ (w @ z)**2 / var
    slope, curve = derivatives(name, t)
    mx, sq = conditional(name, np.linspace(-A, A, 2001), order)
    v = sq - mx**2
    return dict(name=name, mean=mu, variance=var, rho=rho, alpha=rho**2,
                derivative_scope="T term only" if name in MARGINAL else "full",
                **_turns(name, rho), slope_rms=sqrt(np.sum(mass*slope**2)),
                curvature_rms=sqrt(np.sum(mass*curve**2)), fourth=np.sum(mass*z**4)/var**2,
                tail_abs_T=TAIL, tail_share=_tail(name, order)/var,
                M1=m1, M2=m2, M=m1+m2, pure_share=1-m1-m2,
                marginal_min=mx.min(), marginal_max=mx.max(), marginal_range=np.ptp(mx),
                conditional_var_min=v.min(), conditional_var_max=v.max(), conditional_var_at_A=v[-1])


def main():
    rows = [properties(name) for name in ALL]
    for row in rows:
        name = row["name"]
        high = properties(name, 192)
        for k, v in row.items():
            if isinstance(v, (float, np.floating)):
                np.testing.assert_allclose(v, high[k], atol=1e-10, rtol=0, err_msg=f"{name} {k}")
        if name not in LEGACY:
            cfg = spec(name)
            np.testing.assert_allclose([row[k] for k in ("mean", "variance", "alpha", "M")],
                                       [0, 1, cfg["alpha"], cfg["m"]], atol=1e-11, rtol=0)
        print(name, *(f"{row[k]:.8f}" for k in ("alpha", "M", "fourth", "tail_share")))
    path = ROOT/"results/bnn/nonlinear/properties.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot()


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    path = ROOT/"figures/bnn/nonlinear"
    path.mkdir(parents=True, exist_ok=True)
    colors = ("#12618C", "#C63C46", "#358265", "#7A5195")
    t, x = np.linspace(-B, B, 1201), np.linspace(-A, A, 501)
    groups = [
        ("Legacy I", LEGACY[:2], ["T + sin T", "T + cos T"]),
        ("Legacy II", LEGACY[2:], ["sin²T", "cos²T", "sin T"]),
        ("Homogeneous", old.MAIN, ["T", "T + sin T", "sin T"]),
        ("Sine mix", CURVE[3:], [f"α = {a:g}" for a in old.EXTRA]),
        ("Half sine", MATCHED[:2], ["increasing", "tail turn"]),
        ("Tanh", MATCHED[2:4], ["increasing", "central turn"]),
        ("Steepness", ("tanh_inc","steep","sign"), ["tanh(2T)", "tanh(8T)", "sign T"]),
        ("Main effects", ("sine", *MARGINAL), ["none", "linear", "quadratic"]),
        ("Transfer", ("transfer",), ["sin(0.7T)"]),
    ]
    for suffix, rows, title in (("reference", groups[:4], "Original and homogeneous shapes"),
                                 ("matched", groups[4:], "Matched shapes and transfer")):
        fig, axes = plt.subplots(len(rows), 3, figsize=(13, 2.45*len(rows)+1.5))
        fig.subplots_adjust(top=1-.97/fig.get_figheight(), left=.075, right=.985,
                            bottom=.96/fig.get_figheight(), wspace=.22, hspace=.51)
        fig.suptitle(title, x=.04, y=.985, ha="left", weight="bold", fontsize=16)
        for ax, txt in zip(axes[0], ["Standardized T component", "Marginal mean  E[g | x]",
                                     "Conditional moment  E[g² | x]"]):
            ax.set_title(txt, loc="left", fontsize=11, weight="bold", pad=9)
        for axes_row, (label, names, labels) in zip(axes, rows):
            ax, am, av = axes_row
            ax.set_ylabel(label, labelpad=8, fontsize=10, weight="bold")
            if label == "Half sine":
                for a, b in [(-B, -np.pi), (np.pi, B)]:
                    ax.axvspan(a, b, color="#FCE8D8")
            if label == "Tanh":
                ax.axvspan(-TANH_TURN, TANH_TURN, color="#FCE8D8")
            for i, name in enumerate(names):
                style = dict(color=colors[i], lw=1.8, ls=("-", "--", "-.", ":")[i])
                z = interaction(name, t)
                if name == "sign":
                    z[t == 0] = np.nan
                ax.plot(t, z, label=labels[i], **style)
                m, sq = conditional(name, x)
                am.plot(x, m, **style)
                av.plot(x, sq, **style)
            ax.legend(loc="upper left", bbox_to_anchor=(0, -.13), frameon=False, ncol=len(names),
                      borderaxespad=0, fontsize=8.6, handlelength=1.6, columnspacing=1)
            am.set_ylim(-max(1., abs(np.array(am.get_ylim())).max()), max(1., abs(np.array(am.get_ylim())).max()))
            av.set_ylim(bottom=0)
            for a in axes_row:
                a.grid(axis="y", color="#E5EBF0")
                a.set_axisbelow(True)
                a.spines[["top","right"]].set_visible(False)
                a.spines[["left","bottom"]].set_color("#A7B6C0")
                a.tick_params(length=2, labelsize=9)
                a.yaxis.set_major_locator(MaxNLocator(nbins=5))
                r = B if a is ax else A
                a.set_xlim(-r, r)
                a.set_xticks([-r, -r/2, 0, r/2, r], [f"{v:g}" for v in (-r, -r/2, 0, r/2, r)])
        fig.text(.04,.012, "The left column uses T = xy. Both other columns use x. Marginals agree for x and y.   "
                 + ("Shading marks reversals. Left curves exclude added main effects."
                    if suffix == "matched" else "All shapes use population centering and unit variance."),
                 fontsize=9, color="#344E60")
        fig.savefig(path/f"shape_{suffix}.png", dpi=175)
        plt.close(fig)


if __name__ == "__main__":
    main()
