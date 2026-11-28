#!/usr/bin/env python
"""Budget-Resolution Study -- statistics and criteria.

Imports phase2_stats' helpers; never copies them, never edits them.

THE RULE IS FROZEN. Every public entry point here calls `assert_prereg_intact()` first and
raises on a hash mismatch, exactly as Phases 0-3 do. A refusal is the mechanism working.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

PREREG_PATH = ROOT / "BRS" / "preregistration_brs.json"


# --------------------------------------------------------------------- the frozen rule
def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def load_prereg(path=None) -> dict:
    return json.loads(Path(path or PREREG_PATH).read_text())


def prereg_hash(obj=None) -> str:
    d = dict(obj or load_prereg())
    d.pop("_sha256", None)
    return hashlib.sha256(canonical_json(d).encode()).hexdigest()


def prereg_status(path=None) -> str:
    try:
        d = load_prereg(path)
    except FileNotFoundError:
        return "absent"
    return "verified" if d.get("_sha256") == prereg_hash(d) else "mismatch"


class PreregMismatch(RuntimeError):
    pass


def assert_prereg_intact(path=None):
    st = prereg_status(path)
    if st == "absent":
        raise PreregMismatch(
            f"no pre-registration at {path or PREREG_PATH}. The rule must exist and be committed "
            f"BEFORE any run record does.")
    if st != "verified":
        raise PreregMismatch(
            "pre-registration hash does not verify -- REFUSING to produce any number. Restore the "
            "frozen file from git; do not regenerate it, and do not edit it to make this pass.")
    return True


def floor_for(n_seeds: int, n_oracles: int) -> float:
    """1.645 * sqrt(2 / (n_seeds * n_oracles)). BUDGET DOES NOT APPEAR: a larger budget cannot
    lower the floor, it can only make the difference larger."""
    return 1.645 * math.sqrt(2 / (n_seeds * n_oracles))


# --------------------------------------------------------------------- the 5.2.1 common unit
def z_scores(df, metric, arm_col="backbone", oracle_col="oracle", seed_col="seed"):
    '''z(m,o,a) = [X - mean_a X] / SD_pool(m,o);  score(m,a) = mean_o z.

    Output is ALREADY in pooled-seed-SD units. Never multiply a z threshold by an SD again.
    SD_pool is the across-seed SD within (metric, oracle), pooled over arms -- not per arm.
    '''
    arms = [a for a in df[arm_col].dropna().unique()]
    if len(arms) < 2:
        raise ValueError(
            f"z_scores needs >= 2 arms in '{arm_col}', found {len(arms)}: {arms}. Centring on the "
            f"mean across arms makes a single arm identically 0, which reads as 'no effect' when "
            f"it means 'no comparison'.")
    cell = df.groupby([oracle_col, arm_col])[metric].mean().unstack()
    sd = df.groupby([oracle_col, arm_col])[metric].std(ddof=1)
    sd_pool = sd.groupby(level=0).apply(lambda s: np.sqrt(np.nanmean(s.values ** 2)))
    z = cell.sub(cell.mean(axis=1), axis=0).div(sd_pool, axis=0)
    return z, z.mean(axis=0)


def separation(df, metric, arm_col="backbone", **kw):
    """max_a score - min_a score, in z-units."""
    _, score = z_scores(df, metric, arm_col=arm_col, **kw)
    return float(score.max() - score.min())


# --------------------------------------------------------------------- the bootstrap
def _cells(df, metric, arms, arm_col, oracle_col):
    oracles = sorted(df[oracle_col].dropna().unique())
    cells = {(o, a): df[(df[oracle_col] == o) & (df[arm_col] == a)][metric].dropna().values
             for o in oracles for a in arms}
    sd_pool = {}
    for o in oracles:
        vs = [np.nanvar(cells[(o, a)], ddof=1) for a in arms if len(cells[(o, a)]) > 1]
        sd_pool[o] = math.sqrt(np.nanmean(vs)) if vs else float("nan")
    return oracles, cells, sd_pool


def shared_oracle_bootstrap(df, metric, arms=None, arm_col="backbone", oracle_col="oracle",
                            n_boot=None, seed=0, alpha=None, statistic="separation"):
    '''Resample the ORACLE LIST ONCE per draw and use that same list for EVERY arm; then
    resample seeds independently within each (oracle, arm) cell.

    Per-arm oracle resampling destroys the pairing and makes a null true by construction.
    `phase1_stats.flip_pairs` is the WRONG precedent and must not be copied.

    The CI denominator is n_boot, NOT the number of draws that scored: a run with missing cells
    must not be renormalised into looking decisive (Phase 3's Task 4 shipped that bug once and it
    turned a 0.8949 rate into a false 1.0000).
    '''
    assert_prereg_intact()
    pr = load_prereg()
    n_boot = pr["n_boot"] if n_boot is None else n_boot
    alpha = pr["alpha"] if alpha is None else alpha
    arms = list(arms or pr["backbones"])
    rng = np.random.default_rng(seed)

    sub = df[df[arm_col].isin(arms)]
    oracles, cells, sd_pool = _cells(sub, metric, arms, arm_col, oracle_col)

    draws = np.full(n_boot, np.nan)
    for b in range(n_boot):
        picked = rng.choice(oracles, size=len(oracles), replace=True)   # ONCE, shared
        per_arm = {a: [] for a in arms}
        for o in picked:
            s = sd_pool[o]
            if not np.isfinite(s) or s == 0:
                continue
            vals = {}
            for a in arms:
                v = cells[(o, a)]
                if len(v) == 0:
                    vals = {}
                    break
                vals[a] = rng.choice(v, size=len(v), replace=True).mean()
            if not vals:
                continue
            centre = np.mean(list(vals.values()))
            for a in arms:
                per_arm[a].append((vals[a] - centre) / s)
        if all(per_arm[a] for a in arms):
            sc = {a: float(np.mean(per_arm[a])) for a in arms}
            draws[b] = max(sc.values()) - min(sc.values())

    good = draws[np.isfinite(draws)]
    if len(good) == 0:
        return {"statistic": statistic, "metric": metric, "point": float("nan"),
                "lo": float("nan"), "hi": float("nan"), "n_oracles": len(oracles),
                "draws_scored": 0, "n_boot": n_boot, "frac_scored": 0.0}
    return {"statistic": statistic, "metric": metric,
            "point": float(np.mean(good)),
            "lo": float(np.quantile(good, alpha / 2)),
            "hi": float(np.quantile(good, 1 - alpha / 2)),
            "n_oracles": len(oracles), "draws_scored": int(len(good)), "n_boot": n_boot,
            "frac_scored": round(len(good) / n_boot, 4),
            "draws": good}


# --------------------------------------------------------------------- the criteria
def criterion_R(df_budget, metric, budget, **kw):
    """Resolution: is separation distinguishable from this study's own floor?

    'resolved' is a LABEL DERIVED FROM THE CI, never a gate deciding whether the study worked.
    """
    assert_prereg_intact()
    pr = load_prereg()
    fl = pr["floor"]
    r = shared_oracle_bootstrap(df_budget, metric, statistic="separation", **kw)
    r.pop("draws", None)
    resolved = bool(np.isfinite(r["lo"]) and r["lo"] > fl)
    return {**r, "budget": budget, "floor": fl, "resolved": resolved,
            "marginal": bool(np.isfinite(r["lo"]) and not resolved
                             and np.isfinite(r["hi"]) and r["hi"] > fl),
            "note": ("CI excludes the floor from above" if resolved else
                     "CI does not exclude the floor -- NOT evidence of no difference")}


def criterion_T(df_lo, df_hi, metric, seed=0, **kw):
    """Trend: is separation larger at the high budget than at the low one?

    Both budgets are bootstrapped with the SAME rng seed so the oracle resample is paired across
    them; the contrast is then a paired difference, not two independent estimates subtracted.
    """
    assert_prereg_intact()
    a = shared_oracle_bootstrap(df_lo, metric, seed=seed, **kw)
    b = shared_oracle_bootstrap(df_hi, metric, seed=seed, **kw)
    if a["draws_scored"] == 0 or b["draws_scored"] == 0:
        return {"metric": metric, "point": float("nan"), "lo": float("nan"), "hi": float("nan"),
                "grows": False, "note": "a budget had no scored draws"}
    pr = load_prereg()
    n = min(len(a["draws"]), len(b["draws"]))
    d = b["draws"][:n] - a["draws"][:n]
    al = pr["alpha"]
    lo, hi = float(np.quantile(d, al / 2)), float(np.quantile(d, 1 - al / 2))
    return {"metric": metric, "point": float(np.mean(d)), "lo": lo, "hi": hi,
            "sep_low": a["point"], "sep_high": b["point"], "n_paired": int(n),
            "grows": bool(lo > 0),
            "note": ("separation is larger at the high budget" if lo > 0 else
                     "CI includes zero -- no detectable growth, which is NOT proof of none")}


def criterion_V(df_post, df_prev, metric, seed=0, **kw):
    """Version sensitivity: does the TDC PR #171 fix move the measured separation?

    CANNOT establish whether Phase 0's flip survives the fix -- that flip was across SETTINGS and
    this study fixes setting. Never report it as settling that.
    """
    assert_prereg_intact()
    r = criterion_T(df_prev, df_post, metric, seed=seed, **kw)
    r["cannot_establish"] = load_prereg()["prev_slice"]["cannot_establish"]
    r["moves"] = r.pop("grows")
    return r


if __name__ == "__main__":
    print(f"pre-registration: {prereg_status()}")
    pr = load_prereg()
    print(f"floor {pr['floor']} z  (recomputed {floor_for(pr['n_seeds'], len(pr['oracles'])):.6f})")
    print(f"{pr['sweep_size']['core_runs']:,} core + {pr['sweep_size']['prev_runs']:,} prev runs")
