"""Toy with a known answer for the pair model of MNAR with no self-censoring. Not B2, not a table.

    uv run --python 3.11 python docs/reviews/2026-12-22-null-mask-scripts/nsc_toy.py

Two standard Gaussians (x_j, x_k) with correlation rho; M_j ~ Bernoulli(Phi(a + s x_k)), M_k ~ Bernoulli(Phi(a + s x_j)),
independent given (x_j, x_k); a is set for 60% missing. Everything is a quadrature on a grid, so the numbers are exact
up to the grid. Laws of x_j (g is the complete-data density, pi_j(x_k) and pi_k(x_j) the two propensities):

    asked, partner a gap too      p(x_j | M_j=1, M_k=1)  ~  int g pi_j(x_k)       pi_k(x_j) dx_k
    hidden cells, partner a gap   p(x_j | M_j=0, M_k=1)  ~  int g (1 - pi_j(x_k)) pi_k(x_j) dx_k      ("two tokens")
    hidden cells, one token       the mixture of the row above and of rows whose partner was hidden by the sampler

The correction for the second row is a weight r(x_j) = E[ odds_j(X_k) | x_j, M_j=0, M_k=1 ], odds_j = pi_j / (1 - pi_j):
the mean of the propensity odds at the partner's value, under the law of a missing partner given a VISIBLE x_j, which
hidden-cell training estimates without bias (the partner-seen case). The alternative uses complete pairs with the
weight odds_j(x_k) * odds_k(x_j), everything in it observed.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

GRID = np.linspace(-7.0, 7.0, 701)
XJ, XK = np.meshgrid(GRID, GRID, indexing="ij")  # axis 0 is x_j, axis 1 is x_k


def density(rho: float) -> np.ndarray:
    g = np.exp(-(XJ**2 - 2 * rho * XJ * XK + XK**2) / (2 * (1 - rho**2)))
    return g / g.sum()


def mean_j(weight: np.ndarray) -> float:
    return float((XJ * weight).sum() / weight.sum())


def ess(weight: np.ndarray, law: np.ndarray) -> float:
    """Effective sample size per row of ``law`` under ``weight``: (E w)^2 / E w^2."""
    law = law / law.sum()
    return float((law * weight).sum() ** 2 / (law * weight**2).sum())


def case(rho: float, slope: float, rate: float = 0.6, sampler_rate: float = 0.45, self_masking: bool = False) -> dict[str, float]:
    g = density(rho)
    a = norm.ppf(rate) * np.sqrt(1 + slope**2)
    # The truth: what each indicator depends on.
    pi_j = norm.cdf(a + slope * (XJ if self_masking else XK))
    pi_k = norm.cdf(a + slope * (XK if self_masking else XJ))
    asked = g * pi_j * pi_k
    two_tokens = g * (1 - pi_j) * pi_k
    complete = g * (1 - pi_j) * (1 - pi_k)
    one_token = g * (1 - pi_j) * (pi_k + sampler_rate * (1 - pi_k))
    # What the analyst fits: P(M_j = 1 | x_k) on rows where the partner is seen. Under the model it is pi_j itself;
    # under self-masking it is whatever the partner's value says about the column's own.
    seen_k = g * (1 - pi_k)
    fitted = np.clip((seen_k * pi_j).sum(0) / np.maximum(seen_k.sum(0), 1e-300), 1e-12, 1 - 1e-12)  # a function of x_k
    odds = (fitted / (1 - fitted))[None, :]
    # r(x_j): mean odds at the partner's value under p(x_k | x_j, M_j=0, M_k=1), which is ~ g (1 - pi_j) in x_k.
    q = g * (1 - pi_j)
    q = q / np.maximum(q.sum(1, keepdims=True), 1e-300)
    r = (q * odds).sum(1, keepdims=True)
    plug_in = np.interp((q * XK).sum(1), GRID, odds[0])[:, None]  # the odds at the partner's mean: Jensen's gap
    seen_j = g * (1 - pi_j)
    fitted_k = np.clip((seen_j * pi_k).sum(1) / np.maximum(seen_j.sum(1), 1e-300), 1e-12, 1 - 1e-12)  # P(M_k = 1 | x_j), j seen
    odds_k = (fitted_k / (1 - fitted_k))[:, None]
    cap = 20.0
    out = {
        "asked": mean_j(asked),
        "one token": mean_j(one_token),
        "two tokens": mean_j(two_tokens),
        "two tokens, weight r": mean_j(two_tokens * r),
        "two tokens, odds at the partner's value": mean_j(two_tokens * odds),
        "two tokens, plug-in at the mean": mean_j(two_tokens * plug_in),
        f"two tokens, odds capped at {cap:g}": mean_j(two_tokens * np.minimum(odds, cap)),
        "complete pairs, both odds": mean_j(complete * odds * odds_k),
        "ess: weight r": ess(np.broadcast_to(r, g.shape), two_tokens),
        "ess: odds at the partner's value": ess(np.broadcast_to(odds, g.shape), two_tokens),
        f"ess: odds capped at {cap:g}": ess(np.minimum(np.broadcast_to(odds, g.shape), cap), two_tokens),
        "ess: complete pairs": ess(odds * odds_k, complete),
        "share of rows: partner a gap, column seen": float(two_tokens.sum()),
        "share of rows: complete pair": float(complete.sum()),
        "share of rows: both gaps": float(asked.sum()),
    }
    # Partner seen: the asked law and the hidden-cell law, at three values of the partner.
    for value in (-1.0, 0.0, 1.0):
        column = int(np.argmin(np.abs(GRID - value)))
        asked_seen = (g * pi_j * (1 - pi_k))[:, column]
        hidden_seen = (g * (1 - pi_j) * (1 - pi_k))[:, column]
        out[f"partner seen at {value:+.0f}: asked minus hidden"] = float((GRID * asked_seen).sum() / asked_seen.sum() - (GRID * hidden_seen).sum() / hidden_seen.sum())
    return out


def main() -> None:
    print("Mean of x_j (complete-data SD units) where the partner is a gap too; 60% missing; exact up to the grid.\n")
    keys = None
    for rho in (0.3, 0.6, 0.9):
        for slope in (0.5, 1.0, 2.0):
            result = case(rho, slope)
            if keys is None:
                keys = list(result)
            print(f"rho {rho}, slope {slope}")
            for key in keys:
                print(f"    {key:<48} {result[key]:+.4f}")
    print("\nThe assumption fails: self-masking (each gap follows its own value), the same estimator applied blindly.")
    for rho in (0.3, 0.6, 0.9):
        result = case(rho, 2.0, self_masking=True)
        print(f"rho {rho}, slope 2.0: asked {result['asked']:+.4f} | one token {result['one token']:+.4f} | two tokens {result['two tokens']:+.4f}"
              f" | weight r {result['two tokens, weight r']:+.4f} | complete pairs {result['complete pairs, both odds']:+.4f}")
    print("\nMCAR (slope 0): every weight is constant.")
    result = case(0.6, 0.0)
    print(f"asked {result['asked']:+.4f} | two tokens {result['two tokens']:+.4f} | weight r {result['two tokens, weight r']:+.4f} | ess {result['ess: odds at the partner' + chr(39) + 's value']:.3f}")


if __name__ == "__main__":
    main()
