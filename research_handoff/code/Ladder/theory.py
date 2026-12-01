"""The Probe-Payoff Inequality, and the resolution floor.

This module is DERIVATION, not measurement. It is written and frozen before the
ladder sweep runs, so that the predictions it makes are predictions. Nothing
here reads a Study 6 result.

==========================================================================
1. The Probe-Payoff Inequality
==========================================================================
Setting. A fixed oracle budget B. A "selector" is any procedure that spends p
oracle calls on a probe, reads something off it, chooses an exploration setting
(or an algorithm), and runs that choice with the remaining B - p calls. The
probe is paid in the SAME currency the method is scored in - this is what makes
the molecular-optimization setting different from the usual algorithm-selection
one, where feature cost is wall-clock and the evaluation budget is untouched.

Let A_fix(B) be the expected score of the best single fixed setting, chosen on
training oracles, at budget B. Let A_sel(B) be the selector's expected score when
given B calls to optimize with. Both are increasing in B.

The selector's net gain is

    Net(B, p) = A_sel(B - p) - A_fix(B)

                 /                        \     /                      \
    Net(B, p) = | A_sel(B-p) - A_fix(B-p) | - | A_fix(B) - A_fix(B-p) |
                 \                        /     \                      /
                 \________ G(B-p) _______/       \______ D(B,p) ______/

G is the GROSS gain: what conditioning buys at the budget actually available for
optimization. D is the DISPLACEMENT COST: the score given up by handing p calls
to the probe instead of the optimizer. D >= 0 because A_fix is increasing.

    (PPI)   The selector pays  <=>  G(B - p) > D(B, p).

This is an identity, not a model. Its force comes from the next step.

--------------------------------------------------------------------------
1.1 The pre-run test (the useful corollary)
--------------------------------------------------------------------------
Let G*(B) = A_best-per-oracle(B) - A_fix(B) be the ORACLE-BEST CEILING: the gain
from choosing the best setting per oracle with perfect hindsight. Every selector
obeys G(B) <= G*(B), since no rule can beat knowing the answer. Therefore

    (PPI-N)  If  G*(B - p) <= D(B, p),  then NO selector whatsoever can pay
             at (B, p) - however it is built, and whatever features it reads.

Both sides of (PPI-N) are measurable WITHOUT BUILDING A SELECTOR. D comes from
the budget curve of one fixed setting; G* comes from the same factorial sweep,
read with hindsight. So an entire research direction can be ruled out at the
cost of a ladder sweep, before anyone trains a model.

--------------------------------------------------------------------------
1.2 The shape corollary (why a bigger budget may not help)
--------------------------------------------------------------------------
Suppose the budget curve is logarithmic, A(B) = alpha + beta * ln B - the form
most commonly seen for top-k optimization curves, and the form this study fits
and reports. Then

    D(B, p) = beta * ln( B / (B - p) ).

Two probe policies behave in OPPOSITE ways:

  * ABSOLUTE probe, p fixed:        D ~ beta * p / B  ->  0 as B grows.
    The probe gets cheaper. Selection eventually pays if G* does not vanish
    faster than 1/B.

  * PROPORTIONAL probe, p = rho*B:  D = beta * ln(1/(1-rho)),  CONSTANT in B.
    The probe never gets cheaper. No budget rescues selection; only a larger
    G* can.

The second is the realistic case: characterizing a landscape needs a fixed
FRACTION of the run, not a fixed number of calls, because what a probe can
resolve scales with how far the optimizer has travelled. So under log growth,
the usual hope - "it will pay off at the real budget" - is false by construction,
and the only way selection becomes viable is for the spread between settings to
WIDEN with budget. This study measures whether it does.

Note the inequality is scale-free in an important way: beta cancels. Dividing
(PPI-N) through by beta, selection can pay only if the ceiling, expressed in
units of the curve's own log-slope, exceeds ln(1/(1-rho)).

==========================================================================
2. The resolution floor
==========================================================================
Let Delta_o be the true per-oracle difference between two methods, with oracles
drawn from a population (the benchmark's task set is a sample of possible tasks).
With n oracles and m seeds per cell, and the oracle as the unit of analysis,

    Var(mean Delta) = ( sigma_O^2 + sigma_S^2 / m ) / n

where sigma_O^2 is the between-oracle variance of the true difference and
sigma_S^2 the within-oracle seed variance of the difference. The minimum
detectable difference at level alpha and power 1-gamma is

    MDD(n, m) = ( z_{1-alpha/2} + z_{1-gamma} ) * sqrt( (sigma_O^2 + sigma_S^2/m) / n )

Taking m -> infinity gives the quantity that matters for benchmark design:

    (FLOOR)  MDD_floor(n) = ( z_{1-alpha/2} + z_{1-gamma} ) * sigma_O / sqrt(n)

NO number of seeds can detect a difference below MDD_floor(n). Seeds buy down
only the sigma_S^2/m term. A benchmark's resolution is set by HOW MANY TASKS it
has, not by how many times each is repeated - and the standard response to a
noisy result, "run more seeds", cannot work below the floor.

Inverting (FLOOR) gives the number of oracles a claimed gap would need:

    n_required(delta) = ( (z_{1-alpha/2} + z_{1-gamma}) * sigma_O / delta )^2
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import optimize, stats


# ==========================================================================
# Budget-curve families
# ==========================================================================
def _log_form(B, alpha, beta):
    return alpha + beta * np.log(B)


def _power_form(B, alpha, beta, gamma):
    return alpha + beta * np.power(B, gamma)


def _sat_form(B, alpha, tau):
    return alpha * (1.0 - np.exp(-B / tau))


CURVE_FAMILIES: Dict[str, Dict] = {
    "log":        {"fn": _log_form,   "n_par": 2, "p0": lambda B, y: [float(y[0]), 0.01]},
    "power":      {"fn": _power_form, "n_par": 3, "p0": lambda B, y: [0.0, float(y[-1]), 0.3]},
    "saturating": {"fn": _sat_form,   "n_par": 2, "p0": lambda B, y: [float(max(y)) * 1.2,
                                                                      float(np.median(B))]},
}


@dataclass
class CurveFit:
    family: str
    params: Tuple[float, ...]
    aic: float
    rss: float
    n: int

    def predict(self, B):
        return CURVE_FAMILIES[self.family]["fn"](np.asarray(B, dtype=float), *self.params)

    def slope(self, B: float, h: float = 1e-3) -> float:
        """dA/dB by central difference on the fitted form."""
        B = float(B)
        step = max(h, h * B)
        return float((self.predict(B + step) - self.predict(B - step)) / (2 * step))


def fit_budget_curve(budgets: Sequence[float], scores: Sequence[float],
                     family: str) -> Optional[CurveFit]:
    """Least-squares fit of one family. Returns None if it will not converge."""
    B = np.asarray(budgets, dtype=float)
    y = np.asarray(scores, dtype=float)
    if len(B) < CURVE_FAMILIES[family]["n_par"] + 1:
        return None
    spec = CURVE_FAMILIES[family]
    try:
        popt, _ = optimize.curve_fit(spec["fn"], B, y, p0=spec["p0"](B, y), maxfev=200000)
    except Exception:
        return None
    resid = y - spec["fn"](B, *popt)
    rss = float(np.sum(resid ** 2))
    n, k = len(B), spec["n_par"]
    # Gaussian AIC, small-sample corrected (AICc): n is small here by construction.
    if rss <= 0:
        rss = 1e-300
    aic = n * math.log(rss / n) + 2 * k
    if n - k - 1 > 0:
        aic += (2 * k * (k + 1)) / (n - k - 1)
    return CurveFit(family=family, params=tuple(float(p) for p in popt),
                    aic=float(aic), rss=rss, n=n)


def select_budget_curve(budgets, scores) -> Tuple[Optional[CurveFit], Dict[str, float]]:
    """Fit every family; return the lowest-AIC fit and the full AIC table."""
    fits = {f: fit_budget_curve(budgets, scores, f) for f in CURVE_FAMILIES}
    table = {f: (fit.aic if fit else float("nan")) for f, fit in fits.items()}
    ok = [fit for fit in fits.values() if fit is not None]
    if not ok:
        return None, table
    return min(ok, key=lambda f: f.aic), table


# ==========================================================================
# The inequality
# ==========================================================================
def displacement_cost(curve: CurveFit, budget: float, probe: float) -> float:
    """D(B, p) = A(B) - A(B - p), from the fitted curve."""
    if probe <= 0:
        return 0.0
    if probe >= budget:
        return float("inf")
    return float(curve.predict(budget) - curve.predict(budget - probe))


def displacement_cost_empirical(ladder: Dict[float, float], budget: float,
                                probe: float) -> Optional[float]:
    """D(B, p) by log-linear interpolation between measured ladder points only.

    Used as the assumption-free companion to `displacement_cost`: it never
    extrapolates and returns None if (B - p) falls outside the measured range.
    """
    xs = np.array(sorted(ladder), dtype=float)
    ys = np.array([ladder[x] for x in sorted(ladder)], dtype=float)
    lo, hi = budget - probe, budget
    if lo < xs.min() or hi > xs.max() or lo <= 0:
        return None
    a, b = np.interp(np.log([lo, hi]), np.log(xs), ys)
    return float(b - a)


@dataclass
class PPIPrediction:
    budget: float
    probe: float
    ceiling: float          # G*(B - p)
    displacement: float     # D(B, p)
    margin: float           # G* - D; the inequality's slack
    can_pay: bool           # margin > 0  (necessary, never sufficient)


def ppi_predict(ceiling_at: Callable[[float], float], curve: CurveFit,
                budget: float, probe: float) -> PPIPrediction:
    """Evaluate (PPI-N) at one (B, p) cell.

    `can_pay=False` is the strong statement: no selector can win here.
    `can_pay=True` is weak: the ceiling merely leaves room, and a real selector
    still has to capture enough of it.
    """
    g = float(ceiling_at(budget - probe))
    d = displacement_cost(curve, budget, probe)
    return PPIPrediction(budget=float(budget), probe=float(probe), ceiling=g,
                         displacement=d, margin=g - d, can_pay=(g - d) > 0)


def break_even_budget(ceiling_at: Callable[[float], float], curve: CurveFit,
                      rho: float, lo: float = 1e2, hi: float = 1e7) -> Optional[float]:
    """Smallest B at which (PPI-N) stops forbidding a win, for a proportional
    probe p = rho*B. Returns None if the margin keeps the same sign throughout -
    which, under a log curve, is the expected answer.
    """
    def margin(B):
        return ppi_predict(ceiling_at, curve, B, rho * B).margin

    try:
        m_lo, m_hi = margin(lo), margin(hi)
    except Exception:
        return None
    if not (np.isfinite(m_lo) and np.isfinite(m_hi)) or m_lo * m_hi > 0:
        return None
    try:
        return float(optimize.brentq(margin, lo, hi, maxiter=500))
    except Exception:
        return None


def log_slope_ratio(rho: float) -> float:
    """ln(1/(1-rho)) - the constant a log-curve's proportional probe must clear,
    in units of the curve's log-slope beta. See docstring section 1.2."""
    if not 0 < rho < 1:
        raise ValueError(f"rho must lie in (0,1), got {rho}")
    return float(-math.log1p(-rho))


# ==========================================================================
# The resolution floor
# ==========================================================================
@dataclass
class VarianceComponents:
    sigma_oracle: float     # between-oracle SD of the per-oracle difference
    sigma_seed: float       # within-oracle, between-seed SD of the difference
    n_oracles: int
    n_seeds: int


def variance_components(diffs_by_oracle: Dict[str, Sequence[float]]) -> VarianceComponents:
    """Split the variance of a paired difference into between- and within-oracle
    parts by one-way ANOVA moment matching.

    `diffs_by_oracle[o]` is the per-seed difference between the two methods on
    oracle `o`. sigma_seed^2 is the pooled within-oracle variance; sigma_oracle^2
    is the between-oracle variance of the oracle means, with the within-oracle
    sampling term removed. The estimate is clipped at zero, which is standard
    and is reported rather than hidden.
    """
    oracles = [o for o, v in diffs_by_oracle.items() if len(v) >= 1]
    if not oracles:
        raise ValueError("variance_components: no oracles")
    means = np.array([float(np.mean(diffs_by_oracle[o])) for o in oracles])
    withins, ms = [], []
    for o in oracles:
        v = np.asarray(diffs_by_oracle[o], dtype=float)
        ms.append(len(v))
        if len(v) >= 2:
            withins.append(float(np.var(v, ddof=1)))
    m_bar = float(np.mean(ms))
    s2_seed = float(np.mean(withins)) if withins else 0.0
    s2_between = float(np.var(means, ddof=1)) if len(means) >= 2 else 0.0
    s2_oracle = max(0.0, s2_between - s2_seed / max(1.0, m_bar))
    return VarianceComponents(sigma_oracle=math.sqrt(s2_oracle),
                              sigma_seed=math.sqrt(s2_seed),
                              n_oracles=len(oracles), n_seeds=int(round(m_bar)))


def _z(p: float) -> float:
    return float(stats.norm.ppf(p))


def mdd(vc: VarianceComponents, n_oracles: Optional[int] = None,
        n_seeds: Optional[int] = None, alpha: float = 0.05,
        power: float = 0.80) -> float:
    """Minimum detectable difference at (n_oracles, n_seeds)."""
    n = int(n_oracles or vc.n_oracles)
    m = int(n_seeds or vc.n_seeds)
    if n < 1 or m < 1:
        raise ValueError("n_oracles and n_seeds must be >= 1")
    se = math.sqrt((vc.sigma_oracle ** 2 + vc.sigma_seed ** 2 / m) / n)
    return (_z(1 - alpha / 2) + _z(power)) * se


def mdd_floor(vc: VarianceComponents, n_oracles: Optional[int] = None,
              alpha: float = 0.05, power: float = 0.80) -> float:
    """The m -> infinity limit: what no number of seeds can get below."""
    n = int(n_oracles or vc.n_oracles)
    return (_z(1 - alpha / 2) + _z(power)) * vc.sigma_oracle / math.sqrt(n)


def n_oracles_required(vc: VarianceComponents, delta: float, alpha: float = 0.05,
                       power: float = 0.80) -> Optional[int]:
    """Oracles needed to put `delta` above the floor. None if sigma_oracle is 0."""
    if delta <= 0:
        raise ValueError(f"delta must be positive, got {delta}")
    if vc.sigma_oracle <= 0:
        return None
    return int(math.ceil(((_z(1 - alpha / 2) + _z(power)) * vc.sigma_oracle / delta) ** 2))
