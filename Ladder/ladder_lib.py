"""Study 6 - the budget ladder: backbones, exact truncation, and run execution.

Three things live here and nothing else:

1. `run_molga_optimizer` - Mol GA (Tripp & Hernandez-Lobato, arXiv 2310.09267),
   the first of the two backbones proposal 7.2 named and the chain never added.
2. `top_auc_at` - AUC-top-10 recomputed at an arbitrary budget from a recorded
   call buffer. This is what makes the ladder affordable: one 10,000-call run
   yields every smaller budget by exact truncation, with no extra oracle call.
3. `execute_ladder_run` - one (oracle, backbone, setting, seed) cell, recording
   the full buffer so (2) can be applied afterwards.

Nothing here computes a verdict. `analyze_ladder.py` does that, against the
frozen rule.
"""
from __future__ import annotations

import heapq
import importlib.util
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LADDER = ROOT / "Ladder"
RUNS_DIR = LADDER / "runs"


# --------------------------------------------------------------------------
# Phase 0's library is the single source of the oracle wrapper, the ZINC pool,
# the GB-GA operators and the existing three backbones. We import it rather
# than reimplement it, so Study 6 is measured on the same apparatus as the
# chain. `src/phase0_lib.py` is frozen and is never modified by this study.
# --------------------------------------------------------------------------
def p0():
    """Import src/phase0_lib.py as a module.

    One path fix is needed first. The vendored GB-GA `mutate.py` opens with
    `import main.graph_ga.crossover as co`, an absolute import that only
    resolves when `vendor/mol_opt` is on sys.path. phase0_lib adds the
    `graph_ga` directory but not its grandparent, so importing it raises
    `ModuleNotFoundError: No module named 'main'` on a clean checkout.

    phase0_lib is frozen and is not edited to fix this. The path entry is added
    here instead, which changes nothing about what the vendored operators do.
    """
    global _P0
    try:
        return _P0
    except NameError:
        pass
    import sys
    for d in (ROOT / "vendor" / "mol_opt",
              ROOT / "vendor" / "mol_opt" / "main" / "graph_ga"):
        s = str(d.resolve())
        if d.exists() and s not in sys.path:
            sys.path.insert(0, s)
    spec = importlib.util.spec_from_file_location("phase0_lib", ROOT / "src" / "phase0_lib.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _P0 = mod
    return _P0


# ==========================================================================
# 1. Mol GA
# ==========================================================================
# Reimplemented from the paper and the MIT-licensed reference implementation
# (github.com/AustinT/mol_ga). The three things that make it Mol GA and not
# Graph GA, per that repository's own "how does this differ" section:
#
#   (a) parent sampling is UNIFORM QUANTILE sampling, not fitness-proportionate.
#       Paper Appendix A: draw u ~ U[-3, 0], set eps = 10^u, then draw a molecule
#       uniformly from the top-eps fraction. The reference implementation uses the
#       quasi-Monte-Carlo form - a deterministic grid of 25 log-spaced quantiles -
#       and that is what is implemented here.
#   (b) selection is greedy truncation of the UNION of parents and offspring
#       (`heapq.nlargest`), so a parent survives only on merit.
#   (c) the population may be large (reference default 10,000) precisely because
#       (a) stops one high scorer from dominating the mating pool.
#
# Offspring generation is `graph_ga_blended_generation`: each sampled parent goes
# to a mutate-only path with probability `frac_mutate`, otherwise to crossover
# followed by mutation with probability `crossover_mut_rate`.
N_QUANTILE_LEVELS = 25
QUANTILE_LOG_LO = -3.0


@dataclass
class MolGAConfig:
    """Mol GA hyperparameters.

    Defaults follow the configuration the Genetic-GFN authors report searching
    and selecting for PMO: starting population 500, ongoing population 100.
    `offspring_size` is the paper's "most crucial hyperparameter"; the reference
    PMO setting is 5, which at a 10,000-call budget is ~2,000 generations.

    `crossover_mut_rate` is this backbone's ONE exploration knob, matching the
    project's convention of varying a single knob per backbone, and it takes the
    same three values as graph_ga's `mutation_rate` so the ladders are aligned.
    """

    population_size: int = 100
    starting_population_size: int = 500
    offspring_size: int = 5
    crossover_mut_rate: float = 0.01
    frac_mutate: float = 0.10
    n_jobs: int = 1


def uniform_quantile_sampling(population: Sequence[Tuple[float, Any]], n_sample: int,
                              rng: random.Random) -> List[Any]:
    """Sample parents uniformly from 25 log-spaced top fractions.

    `population` is a sequence of (score, item). Mirrors
    mol_ga/sample_population.py::uniform_quantile_sampling, including the
    shuffle and the final truncation to `n_sample`.
    """
    if not population:
        raise ValueError("uniform_quantile_sampling: empty population")
    scores = np.asarray([s for s, _ in population], dtype=np.float64)
    if not np.all(np.isfinite(scores)):
        raise ValueError("uniform_quantile_sampling: non-finite score in population")

    quantiles = 1.0 - np.logspace(QUANTILE_LOG_LO, 0.0, N_QUANTILE_LEVELS)
    per_level = int(math.ceil(n_sample / len(quantiles)))
    samples: List[Any] = []
    for q in quantiles:
        threshold = float(np.quantile(scores, q))
        eligible = [item for score, item in population if score >= threshold]
        if not eligible:                       # degenerate scores -> whole population
            eligible = [item for _, item in population]
        samples.extend(rng.choices(eligible, k=per_level))
    rng.shuffle(samples)
    return samples[:n_sample]


def run_molga_optimizer(oracle, cfg: MolGAConfig, seed: int = 0,
                        log_every: int = 10, verbose: bool = False) -> Dict[str, Any]:
    """Mol GA against a BudgetedOracle. Returns the same record shape as
    phase0_lib.run_ga_optimizer, so downstream analysis is backbone-agnostic."""
    P0 = p0()
    Chem = P0.Chem
    co, mu = P0.co, P0.mu

    P0.set_all_seeds(seed)
    rng = random.Random(seed)
    nprng = np.random.default_rng(seed)
    t_start = time.time()

    pool = P0.ZINC_POOL
    n_start = min(cfg.starting_population_size, len(pool))
    start_idx = nprng.choice(len(pool), size=n_start, replace=False)
    start_smiles = [pool[i] for i in start_idx]

    population: List[Tuple[float, str]] = []
    scores = oracle(start_smiles)
    for smi, sc in zip(start_smiles, scores):
        population.append((float(sc), smi))
    population = heapq.nlargest(cfg.population_size, population, key=lambda t: t[0])

    history: List[Dict[str, Any]] = []
    gen = 0
    n_samples_per_generation = 2 * cfg.offspring_size

    while not oracle.finish:
        gen += 1
        parents_smi = uniform_quantile_sampling(population, n_samples_per_generation, rng)
        parents_mol = [Chem.MolFromSmiles(s) for s in parents_smi]
        parents_mol = [m for m in parents_mol if m is not None]
        if not parents_mol:
            if gen > 50:
                break
            continue

        # --- blended generation: a mutate-only slice, the rest by crossover ---
        # The reference sizes the mutate slice from the requested OFFSPRING count,
        # `int(n_candidates * frac_graph_ga_mutate + 1)`, not from the number of
        # parents sampled (which is 2 * offspring_size). Sizing it from the parent
        # count would roughly double the mutate-only share.
        offspring_mol: List[Any] = []
        n_mut = min(len(parents_mol), int(cfg.offspring_size * cfg.frac_mutate + 1))
        for m in parents_mol[:n_mut]:
            child = mu.mutate(m, cfg.crossover_mut_rate)
            if child is not None:
                offspring_mol.append(child)

        cross_pool = parents_mol[n_mut:] or parents_mol
        n_crossover = max(0, cfg.offspring_size - len(offspring_mol))
        for _ in range(n_crossover):
            a, b = rng.choice(cross_pool), rng.choice(cross_pool)
            child = co.crossover(a, b)
            if child is not None and rng.random() < cfg.crossover_mut_rate:
                child = mu.mutate(child, cfg.crossover_mut_rate)
            if child is not None:
                offspring_mol.append(child)

        offspring_smi = set()
        for m in offspring_mol:
            try:
                offspring_smi.add(Chem.MolToSmiles(m))
            except Exception:
                continue
        if not offspring_smi:
            if gen > 200:
                break
            continue

        # --- union with the old population, then greedy truncation ---
        union_smi = list({s for _, s in population} | offspring_smi)
        union_scores = oracle(union_smi)
        population = heapq.nlargest(
            cfg.population_size, zip((float(s) for s in union_scores), union_smi),
            key=lambda t: t[0])

        if gen % log_every == 0:
            pop_smi = [s for _, s in population]
            history.append({
                "step": gen,
                "n_oracle_calls": len(oracle),
                "batch_mean_score": float(np.mean(union_scores)) if union_scores else 0.0,
                "batch_max_score": float(np.max(union_scores)) if union_scores else 0.0,
                "top10_mean": oracle.top_k_mean(10),
                "population_mean": float(np.mean([s for s, _ in population])),
                "population_diversity": P0.internal_diversity(pop_smi),
                "scaffold_entropy": float(np.log(max(1, P0.n_scaffolds(pop_smi)))),
            })
            if verbose:
                h = history[-1]
                print(f"    gen {gen:5d} | calls {h['n_oracle_calls']:6d} | "
                      f"top10 {h['top10_mean']:.3f}")

        if gen > 40000:
            break

    top10 = oracle.top_k_smiles(10)
    result = oracle.summary()
    result.update({
        "backbone": "mol_ga",
        "steps": gen,
        "wall_s": round(time.time() - t_start, 1),
        "final_scaffold_entropy": history[-1]["scaffold_entropy"] if history else 0.0,
        "n_purged": 0,
        "top10_diversity": P0.internal_diversity(top10),
        "top10_n_scaffolds": P0.n_scaffolds(top10),
        "top100_circles": P0.circles_count(oracle.top_k_smiles(100)),
        "top10_smiles": top10,
        "history": history,
    })
    return result


# Mol GA's exploration ladder, aligned with graph_ga's three mutation rates.
MOLGA_LADDER: Dict[str, MolGAConfig] = {
    "explore_low":  MolGAConfig(crossover_mut_rate=0.001),
    "explore_mid":  MolGAConfig(crossover_mut_rate=0.01),
    "explore_high": MolGAConfig(crossover_mut_rate=0.05),
}
_mr = [MOLGA_LADDER[s].crossover_mut_rate for s in ("explore_low", "explore_mid", "explore_high")]
assert _mr[0] < _mr[1] < _mr[2], f"mol_ga: mutation rate must increase, got {_mr}"


# ==========================================================================
# 2. Exact truncation
# ==========================================================================
def top_auc_at(triples: Sequence[Tuple[str, float, int]], budget: int,
               top_n: int = 10, freq_log: int = 10) -> float:
    """AUC-top-`top_n` at `budget`, from a recorded (smiles, score, index) buffer.

    This is `phase0_lib.BudgetedOracle.top_auc` evaluated as if the run had been
    stopped at `budget` calls. Equivalence to re-running is not assumed: it is
    asserted by `tests/test_ladder.py`, which rebuilds an oracle at each budget
    and compares.

    The running top-`top_n` is kept in a min-heap, so this is O(n log top_n)
    rather than the quadratic form of the original - the original re-sorts the
    whole prefix at every checkpoint, which is affordable at 1,000 calls and is
    not at 10,000.

    One dead branch of the original is deliberately not reproduced: it reads
    `if self.finish and len(buffer) < self.max_oracle_calls`, and `finish` is
    defined as `len(buffer) >= max_oracle_calls`, so the two conditions cannot
    both hold. It never contributes.
    """
    if budget <= 0:
        raise ValueError(f"budget must be positive, got {budget}")
    sel = sorted((t for t in triples if t[2] <= budget), key=lambda t: t[2])
    n = len(sel)
    if n == 0:
        return 0.0

    total, prev, called = 0.0, 0.0, 0
    heap: List[float] = []
    stop = min(n, budget)
    for i, (_smi, score, _idx) in enumerate(sel, start=1):
        if len(heap) < top_n:
            heapq.heappush(heap, score)
        elif score > heap[0]:
            heapq.heapreplace(heap, score)
        if i >= stop:
            break
        if i % freq_log == 0:
            now = float(np.mean(heap))
            total += freq_log * (now + prev) / 2.0
            prev = now
            called = i

    # the final partial segment, over the whole retained buffer
    for _smi, score, _idx in sel[stop:]:
        if len(heap) < top_n:
            heapq.heappush(heap, score)
        elif score > heap[0]:
            heapq.heapreplace(heap, score)
    now = float(np.mean(heap))
    total += (n - called) * (now + prev) / 2.0
    return total / budget


def top_k_mean_at(triples: Sequence[Tuple[str, float, int]], budget: int,
                  k: int = 10) -> float:
    sel = [t for t in triples if t[2] <= budget]
    if not sel:
        return 0.0
    return float(np.mean(sorted((t[1] for t in sel), reverse=True)[:k]))


def buffer_triples(mol_buffer: Dict[str, List[float]]) -> List[Tuple[str, float, int]]:
    """(smiles, score, 1-based call index), in call order."""
    return [(smi, float(v[0]), int(v[1])) for smi, v in
            sorted(mol_buffer.items(), key=lambda kv: kv[1][1])]


# ==========================================================================
# 3. Run execution
# ==========================================================================
BACKBONES_CPU = ("graph_ga", "mol_ga", "reinvent", "augmented_memory")
BACKBONES_GPU = ("genetic_gfn",)
SETTINGS = ("explore_low", "explore_mid", "explore_high")


# How often the optimizers write a history row. Phase 0 used 1 for graph_ga,
# which at a 1,000-call budget is free and at 10,000 is not: each row computes
# `internal_diversity` over the whole population, an O(population^2) Tanimoto
# sweep, and a saturating GA runs thousands of generations to reach 10,000 calls.
#
# History is OBSERVATIONAL. It is read by nothing in this study - Study 6 records
# the call buffer and throws history away - and the functions that build it
# (`internal_diversity`, `n_scaffolds`) draw no random numbers, so thinning it
# cannot move the trajectory. `tests/test_ladder.py` asserts that equality rather
# than relying on the argument.
LOG_EVERY = 100


def run_backbone_ladder(backbone: str, oracle, setting: str, seed: int,
                        verbose: bool = False, log_every: int = LOG_EVERY) -> Dict[str, Any]:
    P0 = p0()
    if backbone == "mol_ga":
        return run_molga_optimizer(oracle, MOLGA_LADDER[setting], seed=seed,
                                   log_every=log_every, verbose=verbose)
    if backbone == "graph_ga":
        return P0.run_ga_optimizer(oracle, P0.EXPLORATION_LADDER[backbone][setting],
                                   seed=seed, log_every=log_every, verbose=verbose)
    if backbone in P0.EXPLORATION_LADDER:
        return P0.run_backbone(backbone, oracle, setting, seed, verbose=verbose)
    raise ValueError(f"unknown or non-local backbone {backbone!r}")


def run_key(oracle: str, backbone: str, setting: str, seed: int) -> str:
    return f"{oracle}__{backbone}__{setting}__seed{seed}"


def run_path(oracle: str, backbone: str, setting: str, seed: int, runs_dir=None) -> Path:
    d = Path(runs_dir or RUNS_DIR)
    return d / f"{run_key(oracle, backbone, setting, seed)}.json"


def record_complete(path: Path) -> bool:
    try:
        rec = json.loads(Path(path).read_text())
    except Exception:
        return False
    return rec.get("status") == "ok" and bool(rec.get("full_buffer"))


def execute_ladder_run(oracle_name: str, backbone: str, setting: str, seed: int,
                       budget: int, runs_dir=None, verbose: bool = False) -> Dict[str, Any]:
    """One cell, run to the TOP of the ladder. Smaller budgets come from
    `top_auc_at` afterwards; they are never run separately."""
    out_dir = Path(runs_dir or RUNS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    P0 = p0()
    orc = P0.make_oracle(oracle_name, budget=budget, freq_log=10)
    t0 = time.time()
    try:
        res = run_backbone_ladder(backbone, orc, setting, seed, verbose=verbose)
        status, err = "ok", None
    except Exception as e:
        res, status, err = {}, "error", f"{type(e).__name__}: {e}"
    rec = dict(res)
    rec.update({
        "oracle": oracle_name, "backbone": backbone, "setting": setting,
        "seed": int(seed), "budget": int(budget), "status": status, "error": err,
        "elapsed_s": round(time.time() - t0, 1), "study": 6,
        "full_buffer": buffer_triples(orc.mol_buffer) if status == "ok" else [],
    })
    rec.pop("history", None)          # the buffer is the record; history is noise here
    run_path(oracle_name, backbone, setting, seed, runs_dir).write_text(json.dumps(rec))
    return rec
