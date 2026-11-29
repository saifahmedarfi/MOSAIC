#!/usr/bin/env python
"""Study 6 tests. Standalone script, like the other suites: exits 0 or raises.

The load-bearing claim is truncation equivalence. The ladder reads four budgets
off one 10,000-call run, which is only legitimate if AUC-top-10 recomputed from a
truncated buffer equals AUC-top-10 from a run that was actually stopped there.
That is asserted here against the frozen oracle implementation, not assumed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Ladder"))

import ladder_lib as L          # noqa: E402
import theory as T              # noqa: E402

N = 0


def check(cond, msg):
    global N
    N += 1
    if not cond:
        raise AssertionError(msg)


def close(a, b, tol=1e-12):
    return abs(float(a) - float(b)) <= tol


# ==========================================================================
print("=== 1. truncation equivalence ===")
# ==========================================================================
P0 = L.p0()
rng = np.random.default_rng(0)


def synthetic_buffer(n):
    """A BudgetedOracle filled with n scored molecules, using a cheap
    deterministic scoring function so the test needs no TDC download."""
    smiles = P0.ZINC_POOL[:n * 2]
    scorer = lambda s: float((abs(hash(s)) % 10_000) / 10_000.0)  # noqa: E731
    orc = P0.BudgetedOracle("synthetic", scorer, max_oracle_calls=n, freq_log=10)
    for s in smiles:
        if orc.finish:
            break
        orc.score_smi(s)
    return orc


FULL = 2000
orc_full = synthetic_buffer(FULL)
triples = L.buffer_triples(orc_full.mol_buffer)
check(len(triples) == FULL, f"expected {FULL} calls, got {len(triples)}")
check([t[2] for t in triples] == list(range(1, FULL + 1)), "call indices must be 1..n in order")

# (a) at the full budget, the truncating implementation must equal the original
check(close(L.top_auc_at(triples, FULL), orc_full.top_auc(10), 1e-10),
      f"full-budget mismatch: {L.top_auc_at(triples, FULL)} vs {orc_full.top_auc(10)}")
print(f"  ok  full budget {FULL}: top_auc_at == BudgetedOracle.top_auc "
      f"({orc_full.top_auc(10):.9f})")

# (b) at every smaller budget, it must equal an oracle that really stopped there
for B in (100, 250, 500, 1000, 1500):
    stopped = P0.BudgetedOracle("synthetic", lambda s: 0.0, max_oracle_calls=B, freq_log=10)
    for smi, score, _idx in triples[:B]:
        stopped.mol_buffer[smi] = [score, len(stopped.mol_buffer) + 1]
    a, b = L.top_auc_at(triples, B), stopped.top_auc(10)
    check(close(a, b, 1e-10), f"budget {B}: truncated {a!r} != stopped {b!r}")
    print(f"  ok  budget {B:5d}: truncated == stopped  ({a:.9f})")

# (c) the heap must not change the answer for other k
for k in (1, 10, 100):
    stopped = P0.BudgetedOracle("synthetic", lambda s: 0.0, max_oracle_calls=777, freq_log=10)
    for smi, score, _idx in triples[:777]:
        stopped.mol_buffer[smi] = [score, len(stopped.mol_buffer) + 1]
    check(close(L.top_auc_at(triples, 777, top_n=k), stopped.top_auc(k), 1e-10),
          f"top_n={k} mismatch at budget 777")
print("  ok  agrees for top_n in {1, 10, 100}")

check(L.top_auc_at([], 100) == 0.0, "empty buffer must score 0")
try:
    L.top_auc_at(triples, 0)
    raise AssertionError("budget 0 must raise")
except ValueError:
    pass
print("  ok  empty buffer and non-positive budget handled")

# ==========================================================================
print("\n=== 2. Mol GA: uniform quantile sampling ===")
# ==========================================================================
import random  # noqa: E402

pop = [(float(i) / 100.0, f"mol{i}") for i in range(100)]
r = random.Random(0)
s = L.uniform_quantile_sampling(pop, 200, r)
check(len(s) == 200, f"expected 200 samples, got {len(s)}")
check(all(x.startswith("mol") for x in s), "samples must come from the population")
print(f"  ok  returns exactly n_sample ({len(s)})")

# the top of the population must be oversampled relative to uniform: every one of
# the 25 log-spaced levels contains the best molecule, only one contains the worst
from collections import Counter  # noqa: E402

cnt = Counter(L.uniform_quantile_sampling(pop, 5000, random.Random(1)))
check(cnt["mol99"] > cnt["mol0"] * 10,
      f"top molecule must be heavily oversampled: top={cnt['mol99']} bottom={cnt['mol0']}")
print(f"  ok  top-ranked oversampled vs bottom ({cnt['mol99']} vs {cnt['mol0']})")

# determinism given the seed
check(L.uniform_quantile_sampling(pop, 50, random.Random(7))
      == L.uniform_quantile_sampling(pop, 50, random.Random(7)), "sampling must be seed-deterministic")
print("  ok  seed-deterministic")

# degenerate populations must not crash
flat = [(0.0, f"m{i}") for i in range(10)]
check(len(L.uniform_quantile_sampling(flat, 20, random.Random(0))) == 20,
      "all-equal scores must still sample")
print("  ok  all-equal scores handled")
for bad in ([], [(float("nan"), "x")]):
    try:
        L.uniform_quantile_sampling(bad, 5, random.Random(0))
        raise AssertionError(f"must reject {bad!r}")
    except ValueError:
        pass
print("  ok  empty and NaN populations rejected")

# the ladder's one knob must be monotone
rates = [L.MOLGA_LADDER[s].crossover_mut_rate for s in L.SETTINGS]
check(rates == sorted(rates) and len(set(rates)) == 3, f"mol_ga ladder not monotone: {rates}")
print(f"  ok  exploration ladder monotone {rates}")

# ==========================================================================
print("\n=== 3. theory: the budget curve ===")
# ==========================================================================
B = np.array([500, 1000, 2000, 5000, 10000], dtype=float)
alpha, beta = 0.2, 0.05
fit, table = T.select_budget_curve(B, alpha + beta * np.log(B))
check(fit is not None and fit.family == "log", f"a log curve must be recovered, got {table}")
check(close(fit.params[0], alpha, 1e-6) and close(fit.params[1], beta, 1e-6),
      f"parameters not recovered: {fit.params}")
print(f"  ok  log curve recovered exactly: alpha={fit.params[0]:.6f} beta={fit.params[1]:.6f}")

sat = T.fit_budget_curve(B, 0.9 * (1 - np.exp(-B / 1500.0)), "saturating")
check(sat is not None and close(sat.params[1], 1500.0, 1.0), "saturating curve not recovered")
print(f"  ok  saturating curve recovered: tau={sat.params[1]:.1f}")

# the slope of a log curve is beta/B
for b in (1000.0, 10000.0):
    check(close(fit.slope(b), beta / b, 1e-6), f"slope wrong at {b}: {fit.slope(b)}")
print("  ok  dA/dB = beta/B")

print("\n=== 4. theory: the shape corollary ===")
# a PROPORTIONAL probe costs the same at every budget under log growth ...
for rho in (0.1, 0.3, 0.5):
    want = beta * T.log_slope_ratio(rho)
    vals = [T.displacement_cost(fit, b, rho * b) for b in (1000, 5000, 10000, 100000)]
    check(all(close(v, want, 1e-9) for v in vals),
          f"proportional probe must be budget-invariant at rho={rho}: {vals}")
    print(f"  ok  rho={rho}: D == beta*ln(1/(1-rho)) == {want:.6f} at every budget")

# ... while an ABSOLUTE probe gets cheaper as the budget grows
absd = [T.displacement_cost(fit, b, 300) for b in (1000, 5000, 10000, 100000)]
check(all(absd[i] > absd[i + 1] for i in range(len(absd) - 1)),
      f"absolute probe cost must fall with budget: {absd}")
check(close(absd[-1], beta * 300 / 100000, 1e-5), "absolute cost must approach beta*p/B")
print(f"  ok  absolute probe p=300 decays with budget: "
      f"{absd[0]:.6f} -> {absd[-1]:.8f}")

print("\n=== 5. theory: the inequality ===")
# a ceiling below the displacement cost forbids a win, whatever the selector is
pred = T.ppi_predict(lambda b: 0.001, fit, 1000, 300)
check(not pred.can_pay and pred.margin < 0, "a tiny ceiling must forbid a win")
print(f"  ok  ceiling 0.001 < D {pred.displacement:.6f}: can_pay={pred.can_pay}")
pred2 = T.ppi_predict(lambda b: 0.5, fit, 1000, 300)
check(pred2.can_pay and pred2.margin > 0, "a large ceiling must leave room")
print(f"  ok  ceiling 0.500 > D {pred2.displacement:.6f}: can_pay={pred2.can_pay}")
check(T.displacement_cost(fit, 1000, 0) == 0.0, "a zero probe must cost nothing")
check(T.displacement_cost(fit, 1000, 1000) == float("inf"), "a probe equal to the budget is infinite")
print("  ok  zero and total probes handled")

# with a constant ceiling and a proportional probe, no budget breaks even
check(T.break_even_budget(lambda b: 0.001, fit, rho=0.3) is None,
      "a constant sub-threshold ceiling must never break even under log growth")
print("  ok  break_even_budget returns None when the margin never changes sign")

print("\n=== 6. theory: the resolution floor ===")
vc = T.VarianceComponents(sigma_oracle=0.05, sigma_seed=0.02, n_oracles=9, n_seeds=5)
m_small, m_big = T.mdd(vc, n_seeds=5), T.mdd(vc, n_seeds=100000)
floor = T.mdd_floor(vc)
check(m_small > m_big > floor - 1e-9, f"MDD must fall toward the floor: {m_small} {m_big} {floor}")
check(close(m_big, floor, 1e-5), "MDD must converge to the floor as seeds grow")
print(f"  ok  MDD(m=5)={m_small:.5f} -> MDD(m=1e5)={m_big:.5f} -> floor={floor:.5f}")

# seeds cannot cross the floor; oracles can
check(T.mdd(vc, n_seeds=10**9) > floor * 0.999999, "no seed count may beat the floor")
check(T.mdd_floor(vc, n_oracles=36) < floor, "more oracles must lower the floor")
check(close(T.mdd_floor(vc, n_oracles=36), floor / 2.0, 1e-9), "floor must scale as 1/sqrt(n)")
print(f"  ok  floor scales 1/sqrt(n): n=9 {floor:.5f} -> n=36 {T.mdd_floor(vc, n_oracles=36):.5f}")

need = T.n_oracles_required(vc, 0.01)
check(need and need > 9, f"detecting 0.01 must need more than 9 oracles, got {need}")
print(f"  ok  detecting delta=0.010 needs {need} oracles")
check(T.n_oracles_required(T.VarianceComponents(0.0, 0.02, 9, 5), 0.01) is None,
      "zero between-oracle variance has no oracle requirement")
print("  ok  zero between-oracle variance handled")

# variance decomposition must recover planted components
g = np.random.default_rng(3)
so, ss, n_o, n_s = 0.04, 0.015, 400, 40
planted = {f"o{i}": list(g.normal(g.normal(0.0, so), ss, n_s)) for i in range(n_o)}
est = T.variance_components(planted)
check(abs(est.sigma_oracle - so) < 0.006, f"sigma_oracle {est.sigma_oracle:.4f} != {so}")
check(abs(est.sigma_seed - ss) < 0.003, f"sigma_seed {est.sigma_seed:.4f} != {ss}")
print(f"  ok  recovers planted components: sigma_O {est.sigma_oracle:.4f} (true {so}), "
      f"sigma_S {est.sigma_seed:.4f} (true {ss})")

# a pure-noise difference must not manufacture between-oracle variance
pure = {f"o{i}": list(g.normal(0.0, ss, 60)) for i in range(60)}
check(T.variance_components(pure).sigma_oracle < 0.004,
      "no between-oracle variance may be invented from seed noise")
print("  ok  no between-oracle variance invented from pure seed noise")

# ==========================================================================
print("\n=== 7. history thinning does not move the run ===")
# ==========================================================================
# Study 6 raises `log_every` from Phase 0's 1 to 100, because each history row
# runs an O(population^2) Tanimoto sweep and a saturating GA needs thousands of
# generations to reach 10,000 calls. History is observational and the functions
# that build it draw no random numbers, so the trajectory must be untouched.
# That is asserted here rather than argued.
scorer = lambda s: float((abs(hash(s)) % 10_000) / 10_000.0)  # noqa: E731

for backbone in ("graph_ga", "mol_ga"):
    got = {}
    for le in (1, 100):
        orc = P0.BudgetedOracle(f"synthetic_{backbone}", scorer,
                                max_oracle_calls=400, freq_log=10)
        res = L.run_backbone_ladder(backbone, orc, "explore_mid", 0, log_every=le)
        got[le] = (res["auc_top10"], len(orc), tuple(sorted(orc.mol_buffer)))
    check(got[1][0] == got[100][0],
          f"{backbone}: auc changed with log_every ({got[1][0]!r} vs {got[100][0]!r})")
    check(got[1][1] == got[100][1], f"{backbone}: call count changed with log_every")
    check(got[1][2] == got[100][2],
          f"{backbone}: the set of molecules scored changed with log_every")
    print(f"  ok  {backbone}: identical auc, call count and molecule set "
          f"(auc={got[1][0]:.12f}, {got[1][1]} calls)")

print("\n" + "=" * 74)
print(f"{N} assertions passed")
print("=" * 74)
sys.exit(0)
