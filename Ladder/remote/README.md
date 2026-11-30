# Study 6 on a GPU box — what to run, and what to send back

Everything in Study 6 that runs without a GPU has already been run on the Linux
box. This directory is the remainder: **one backbone, `genetic_gfn`**, which
trains a GFlowNet and is not affordable on CPU.

Nothing here changes a frozen file, re-runs an existing sweep, or touches a
pre-registration. `Ladder/preregistration_ladder.json` is already frozen and
committed; these runs are evaluated against it exactly as the local ones are.

---

## Why this one backbone is separate

Proposal §7.2 named five backbones. The chain ran three (`graph_ga`,
`reinvent`, `augmented_memory`). The two it never added are:

| backbone | status |
|---|---|
| `mol_ga` | **done locally.** Reimplemented in `Ladder/ladder_lib.py` from the paper and the MIT reference implementation, with its sampling rule tested in `tests/test_ladder.py`. CPU only. |
| `genetic_gfn` | **this directory.** Trains a GFlowNet with trajectory-balance loss; needs a GPU. |

The frozen rule already declares `genetic_gfn` as `gpu_required` and already
says, in writing and before any result existed, that if it is never run then
every criterion is evaluated on the backbones that were and **the absence is
reported as an absence**. So these runs are a strict addition. If they never
happen, Study 6 is still complete and still honest — it is just missing one of
five backbones, and says so.

---

## 1. Environment

The oracles must match the rest of the project exactly, or the runs are not
comparable:

```
PyTDC        1.1.15
rdkit        2026.09.2
scikit-learn 1.2.2      # pinned project-wide; see the hazard note below
```

> [!WARNING]
> **`scikit-learn` must be exactly 1.2.2.** On ≥1.3 the TDC `drd2` / `jnk3` /
> `gsk3b` oracles load *silently* and return 0.0 for every molecule. None of
> Study 6's nine oracles is sklearn-backed, so this cannot bite this study — but
> the pin is project-wide and `phase0_lib` runs a tripwire on it, so keep it.

```bash
conda env create -f Ladder/remote/environment-gpu.yml
conda activate mosaic-gpu
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

PyTDC needs two fixes that the Linux box also needed, both documented in
`Phase 0/PHASE0_RESULTS.md`:

1. install it with `--no-deps` (it otherwise drags in `tiledbsoma` and upgrades numpy);
2. create `<site-packages>/rdkit/six.py` containing `iteritems`/`itervalues`/`iterkeys`,
   because TDC's `chem_utils/oracle/oracle.py` does `from rdkit.six import iteritems`
   and re-raises the failure as a misleading *"Please install rdkit"*.

## 2. Get the reference implementation

`genetic_gfn` is **not** vendored in this repository and is not reimplemented
here. Shipping an untested from-scratch GFlowNet would put an unverifiable
backbone into a pre-registered study, which is worse than a declared absence.
Use the authors' code:

```bash
git clone https://github.com/hyeonahkimm/genetic_gfn.git vendor/genetic_gfn
```

Reference: Kim, Kim, Choi & Park, *Genetic-guided GFlowNets for Sample Efficient
Molecular Optimization*, NeurIPS 2024 (arXiv 2402.05961).

### 2.1 The layout, verified — not guessed

Checked against the authors' repository on **2026-11-30** through the GitHub
contents API. Earlier drafts of this adapter guessed wrong, so these are the facts
it is now written against:

| | |
|---|---|
| top-level `main/` | **does not exist** — an earlier draft imported from it |
| PMO code lives in | `pmo/main/` |
| the optimizer | `pmo/main/genetic_gfn/run.py` |
| the class | **`Genetic_GFN_Optimizer`** — underscore after `Genetic` |
| its hook | `_optimize(self, oracle, config)`, from `BaseOptimizer` in `main.optimizer` |
| sys.path needs | **both** `pmo/` and `pmo/main/genetic_gfn/`, because `run.py` does flat imports (`from utils import Variable`, `from model import RNN`, `from data_structs import Vocabulary`) |
| extra packages | `polyleven`, `wandb`, `joblib`, `pandas` — none is in this project's environment |

```bash
pip install polyleven wandb joblib pandas
```

The adapter calls `_optimize(oracle, cfg)` **directly** rather than the authors'
`optimize()`. That is deliberate: `optimize()` wraps the oracle in their own
budget bookkeeping, and we need the budget, the canonical dedupe and the call
trace to stay ours, or `genetic_gfn`'s numbers are not comparable with the other
four backbones.

### 2.2 ⚠ The PyTDC conflict — read this before you run anything

The authors' README asks for **PyTDC 0.4.0**, Python 3.7 and PyTorch 1.12.1. This
project pins **PyTDC 1.1.15**, and every one of the 270+ runs in Study 6 used
1.1.15.

**Do not run `genetic_gfn` against PyTDC 0.4.0.** §8 of the paper documents that
an upstream TDC bug fix (PR #171) barely perturbs bulk chemical space while almost
completely reordering the top ten molecules the primary metric integrates — rank
correlation falls to 0.769 and 0.701 on optimizer-produced molecules, and for one
oracle the top ten come out *anti-correlated*. A `genetic_gfn` AUC computed under
0.4.0 would therefore not be comparable with the other four backbones, and the
ladder's cross-backbone comparison would be void. The verdict would be worthless
in exactly the way this project exists to avoid.

So: keep **PyTDC 1.1.15** and this project's `BudgetedOracle`, and borrow only the
authors' *optimizer*. Their code imports `from tdc import Evaluator`, which must
resolve against 1.1.15 too.

If their optimizer genuinely cannot run under PyTDC 1.1.15 and PyTorch ≥ 2, then
**stop and report that**, rather than downgrading the oracle. A declared absence is
a result this study can carry; an incomparable number is not. The frozen rule
already declares `genetic_gfn` as NOT RUN, so stopping costs the study nothing it
has not already accounted for.

## 3. Run

```bash
python Ladder/remote/run_genetic_gfn.py --workers 1 --check-only   # wiring test, no training
python Ladder/remote/run_genetic_gfn.py --workers 1                # the real sweep
```

`--check-only` runs every step except the GFlowNet itself and tells you whether
the oracle wiring, the frozen-rule digest and the record format are right. **Run
it first** — it takes seconds and catches the setup problems that would
otherwise surface hours into the sweep.

The sweep is **resume-safe**: a completed cell is skipped, so you can stop and
restart it freely.

**Grid:** 9 oracles × 3 settings × *N* seeds (whatever the frozen rule says),
each run to **10,000 oracle calls**. The four smaller ladder budgets are read
off the recorded buffer afterwards by exact truncation — do **not** run them
separately.

## 4. Send back

Just the records:

```bash
tar czf genetic_gfn_runs.tar.gz Ladder/runs/*genetic_gfn*.json
```

Each record carries its own `prereg_sha256`. Drop them into `Ladder/runs/` here
and re-run:

```bash
python Ladder/analyze_ladder.py
```

The criteria and the verdict are already frozen, so adding this backbone cannot
change how the result is judged — only what it is judged on.

## 5. If it does not work

Say so and stop. A backbone that fails to run is reported as a backbone that
failed to run. Do **not** substitute a different optimizer, a different budget or
a different oracle to get a number out — the frozen rule prohibits all three, and
a missing backbone costs this study far less than a quietly swapped one.
