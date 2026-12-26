"""Population signal geometry under the original independent uniforms. No fitted model."""
import csv
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .. import design
from .base import FORMAL, RESULTS

DGPS = {"sine": "sine", "product": 1.0}
ORDER = 2 * design.ORDER
D = 10
A = design.HALF_WIDTH
PAIRS = tuple((j, j + 1) for j in range(0, design.ACTIVE, 2))
PRODUCT_WEIGHTS = np.sqrt(design.BASE_SHARES) / np.sqrt(design.V)


def pairs(dgp):
    return PAIRS + ((0, 2),) if dgp == "sine" else PAIRS


def sine_term(x, y, index):
    term = np.sin(x + y)
    if index < 2:
        term += 0.5 * x * y / (A**2 / 3)
    return term


def conditional_signal(x, dgp, center, scale, selected):
    """E[f* | X_selected]. Use the seed's fixed shift and scale, even on the empty set."""
    g = np.zeros(len(x))
    if dgp == "product":
        terms = design._terms((x[:, :design.ACTIVE:2] * x[:, 1:design.ACTIVE:2]).T)
    for index, (i, j) in enumerate(pairs(dgp)):
        if not (selected[i] or selected[j]):
            # Each sine term and each centered product term has mean zero.
            continue
        value = x[:, i if selected[i] else j]
        both = selected[i] and selected[j]
        if dgp == "sine":
            g += sine_term(x[:, i], x[:, j], index) if both else np.sinc(A / np.pi) * np.sin(value)
        else:
            # E[cos(t U)] = sinc(A t / pi), E[sin(t U)] = E[t U] = 0.
            if both:
                h = terms[:, index]
            elif index == 1:
                h = np.sinc(A * value / np.pi)
            elif index in (2, 3):
                h = (1 + (-1 if index == 2 else 1) * np.sinc(2 * A * value / np.pi)) / 2
            else:
                h = 0.
            g += PRODUCT_WEIGHTS[index] * (h - design.MU[index])
    return (g - center) * scale


@dataclass
class Geometry:
    variance: float  # before final signal_scale
    main: np.ndarray  # all the following contributions are fractions of variance
    interactions: dict
    degrees: np.ndarray  # index d - 1 for degree d

    @property
    def total(self):
        shares = self.main.copy()
        for (i, j), weight in self.interactions.items():
            shares[[i, j]] += weight
        return shares

    @cached_property
    def coverage(self):
        """C(S) for all 2^10 active masks. Bit 0 is X1."""
        masks = np.arange(1 << design.ACTIVE)[:, None]
        chosen = (masks & (1 << np.arange(design.ACTIVE))) != 0
        scores = chosen @ self.main
        for (i, j), weight in self.interactions.items():
            scores += weight * (chosen[:, i] & chosen[:, j])
        np.testing.assert_allclose(scores[-1], 1., atol=1e-13, rtol=0.)
        scores[-1] = 1.  # exact identity for complete support
        return scores

    def score(self, selected):
        return self.coverage[sum(1 << int(j) for j in np.flatnonzero(selected[:design.ACTIVE]))]

    @cached_property
    def bounds(self):
        best = np.zeros(design.P + 1)
        for mask, score in enumerate(self.coverage):
            k = mask.bit_count()
            best[k] = max(best[k], score)
        return np.maximum.accumulate(best)


def geometry(dgp, order=ORDER):
    nodes, mass = np.polynomial.legendre.leggauss(order)
    x, w = A * nodes, mass / 2
    basis = np.polynomial.legendre.legvander(nodes, D)[:, 1:]
    projection = (basis * np.sqrt(2 * np.arange(1, D + 1) + 1) * w[:, None]).T
    if dgp == "product":
        h = design._terms([np.outer(x, x)] * len(PAIRS))
        terms = np.moveaxis((h - design.MU) * PRODUCT_WEIGHTS, -1, 0)
    else:
        terms = [sine_term(x[:, None], x, m) for m in range(len(pairs(dgp)))]

    additive = np.zeros((design.ACTIVE, order))
    interactions = {}
    degree = np.zeros(D)
    for (i, j), term in zip(pairs(dgp), terms, strict=True):
        left, right = term @ w, w @ term
        mean = left @ w
        additive[i] += left - mean
        additive[j] += right - mean
        remainder = term - left[:, None] - right[None, :] + mean
        interactions[i, j] = w @ (remainder**2) @ w
        coefs = projection @ remainder @ projection.T
        for d in range(2, D + 1):
            degree[d - 1] += sum(coefs[r - 1, d - r - 1]**2 for r in range(1, d))

    # In particular, X1 and X3 have contributions from two pairs each.
    main = additive**2 @ w
    degree += np.sum((additive @ projection.T)**2, axis=0)
    variance = main.sum() + sum(interactions.values())
    return Geometry(variance, main / variance, {k: v / variance for k, v in interactions.items()},
                    degree / variance)


def write_table(name, rows):
    RESULTS.mkdir(exist_ok=True, parents=True)
    with (RESULTS / f"{name}.csv").open("w", encoding="utf-8", newline="") as file:
        columns = dict.fromkeys(key for row in rows for key in row)
        writer = csv.DictWriter(file, fieldnames=list(columns), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    summary, effects, interactions, degrees, bounds = [], [], [], [], []
    for dgp, t in DGPS.items():
        coarse, fine = geometry(dgp, design.ORDER), geometry(dgp)
        variances = np.array([fine.variance * design.generate(seed, t)["signal_scale"]**2
                              for seed in FORMAL])
        # Post-scaling F for product is conditional on the original 5000-row simulation.
        cumulative = fine.degrees.cumsum()
        first = {f"degree_{q}": next((i for i, p in enumerate(cumulative, 1) if p >= q / 100),
                                     ">10") for q in (80, 90, 95, 99)}
        error = max(np.max(np.abs(a - b)) for a, b in (
            (coarse.coverage, fine.coverage), (coarse.total, fine.total),
            (np.array(list(coarse.interactions.values())), np.array(list(fine.interactions.values()))),
            (coarse.degrees, fine.degrees), (coarse.degrees.cumsum(), cumulative)))
        summary.append(dict(dgp=dgp, seed_min=min(FORMAL), seed_max=max(FORMAL),
                            variance_before_scale=fine.variance, signal_var_mean=variances.mean(),
                            signal_var_min=variances.min(), signal_var_max=variances.max(),
                            noise_var=1., snr_mean=variances.mean(), additive_share=fine.main.sum(),
                            weakest_total=fine.total.min(), first4=fine.coverage[15],
                            remaining=1 - fine.coverage[15], **first, order=ORDER,
                            check_order=design.ORDER, max_share_abs_diff=error,
                            variance_before_scale_abs_diff=abs(coarse.variance - fine.variance)))
        effects.extend(dict(dgp=dgp, variable=i + 1, main_share=m, total_share=s)
                       for i, (m, s) in enumerate(zip(fine.main, fine.total)))
        interactions.extend(dict(dgp=dgp, i=i + 1, j=j + 1, interaction_share=s)
                            for (i, j), s in fine.interactions.items())
        degrees.extend(dict(dgp=dgp, degree=d, increment=inc, cumulative=cum)
                       for d, (inc, cum) in enumerate(zip(fine.degrees, cumulative), 1))
        bounds.extend(dict(dgp=dgp, k=k, B=b) for k, b in enumerate(fine.bounds))
    for name, rows in (("difficulty", summary), ("effects", effects), ("interactions", interactions),
                       ("degrees", degrees), ("bounds", bounds)):
        write_table(name, rows)


if __name__ == "__main__":
    main()
