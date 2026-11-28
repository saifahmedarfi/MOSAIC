# GPU cluster: what is worth running, and the exact files to move

**Short answer: nothing currently outstanding needs a GPU.** The accounting is below. One
experiment *would* justify a cluster, and it does not exist yet — it needs a pre-registration
before a single run, which is the project's own non-negotiable, not caution on my part.

---

## 1. GPU accounting — why the pending work doesn't need the hardware

| phase | backbones | GPU? | state |
|---|---|---|---|
| 0 | `reinvent`, `augmented_memory`, `graph_ga` | **yes** | done, `PARTIAL`, frozen |
| 1 | `reinvent`, `augmented_memory`, `graph_ga` | **yes** | done, `NULL`, frozen |
| 2 | `reinvent`, `augmented_memory`, `graph_ga` | **yes** | done, `REFUSED`, frozen |
| 3 | `graph_ga` only | **no** | Stage B never ran; stop condition fired |

`src/phase3_source.py:37` states it outright: *"No GPU. All three arms are `graph_ga`, which
touches no torch or CUDA."* Phase 3 is the only unrun sweep, it is CPU-bound Python + RDKit, and
Stage A returned `UNRESOLVABLE` (δ_P = 0.019 against a 0.14 floor), so there is no frozen rule for
it to run against. `run_sweep_phase3.py` refuses to start, by design.

The six blocks in [`RUN_LIST.md`](RUN_LIST.md) are all CPU and finish in seconds to minutes. The
GPU work in this project is already done.

**Only thing on the GPU, when one is used:** a 4.18 M-parameter SMILES RNN, ~1.0–1.5 GB VRAM per
run, ~4.4 GB observed at 12 concurrent workers. One card of any modern size is enough.
**Throughput is set by core count**, because every PMO oracle and all of `graph_ga` are CPU-bound.
Request cores, not VRAM.

## 2. The one experiment that would justify a cluster

**The budget ladder.** Re-measure the design across oracle budgets — 1,000 → 2,500 → 5,000 →
10,000 — to find where the benchmark starts resolving a difference at all.

Why this and nothing else:

- It is **the open question** the novelty check identified. PMO's official budget is **10,000**;
  every result in this project is at **1,000**. No study surfaced that reports rank stability
  across seeds and budgets directly ([`NOVELTY_CHECK.md`](NOVELTY_CHECK.md) §2).
- It **directly tests** what Studies 3 and 4 converge on. The ceiling reading predicts the effect
  becomes resolvable as budget grows. That is falsifiable, and this is the experiment that
  falsifies it.
- It **needs the GPU**, because `reinvent` and `augmented_memory` are in the design.
- It is **cluster-scale**. Extrapolating from the one recorded figure — Phase 2's 405 runs in
  180.4 min at 12 workers at 1,000 calls:

| budget | 405 runs, wall @12 workers |
|---:|---:|
| 1,000 | 3.0 h *(recorded)* |
| 2,500 | 7.5 h |
| 5,000 | 15.0 h |
| 10,000 | 30.1 h |

Full ladder ≈ **1,620 runs, ~55 h** at 12 workers — which is exactly the shape of job a cluster
exists for, and painful on one desktop. *(Linear extrapolation in oracle calls; the only measured
point is the 1,000-call row.)*

### Why I am not handing you runnable files for it

Two lines from `CLAUDE.md`, both of which this would violate if done as a sweep first:

> `preregistration.json` is frozen and **must be committed before any sweep run exists**.

> Never adjust a criterion, α, feature list, oracle set, seed set or **budget** to change the
> verdict. Stop and ask instead.

**Budget is explicitly on the do-not-adjust list.** Re-running Phase 1's design at ten times the
budget after seeing a `NULL` is precisely the move the pre-registration exists to block, and a
reviewer will read it that way no matter how it is described afterwards.

It becomes legitimate as a **new study with its own frozen rule**, asking a different question:
not *"does the flip exist"* (answered: `NULL`) but *"at what oracle budget does this benchmark
resolve any difference between these methods"*. There, budget is the independent variable by
design rather than a dial turned after a disappointing result. The order is non-negotiable:

1. design doc → 2. pre-registration JSON + SHA-256 → 3. **commit it** → 4. then sweep.

Say the word and I'll write steps 1–2. Step 3 is yours. I will not write a runner before step 3.

## 3. Exact files to move to a cluster

Most of what a run needs is **gitignored**, so `git clone` alone will not give you a working tree.

### 3a. From git (one command)

```bash
git clone https://github.com/saifahmedarfi/MOSAIC.git && cd MOSAIC
```

That carries all source, the frozen pre-registrations, the sweep runners and the results docs.

### 3b. Must be transferred separately — not in git

| path | size | why it is not in git | required for |
|---|---:|---|---|
| `vendor/` | **1.3 GB** | `.gitignore` | all phases |
| ` └ vendor/mol_opt/main/reinvent/data/Prior.ckpt` | 16,697,208 B | inside `vendor/` | `reinvent`, `augmented_memory` |
| ` └ vendor/mol_opt/main/reinvent/data/Voc` | 206 B | inside `vendor/` | `reinvent`, `augmented_memory` |
| ` └ vendor/mol_opt/main/graph_ga/crossover.py` | — | inside `vendor/` | `graph_ga`, all phases |
| ` └ vendor/mol_opt/main/graph_ga/mutate.py` | — | inside `vendor/` | `graph_ga`, all phases |
| `vendor/checksums.json` | 4 hashes | inside `vendor/` | **integrity check after transfer** |
| `data/` | empty until first run | `.gitignore` | `data/zinc_pool.txt`, auto-fetched |

```bash
# from the Windows box, to the cluster
rsync -av --progress vendor/ user@cluster:~/MOSAIC/vendor/
```

`data/zinc_pool.txt` does **not** need transferring — `src/phase0_source.py:1537` fetches it via
`MolGen(name="ZINC", path=DATA_DIR)` on first use. Transfer it only if the cluster's compute nodes
have no outbound network.

### 3c. Verify the transfer before spending an allocation

```bash
python - <<'PY'
import hashlib, json, pathlib
root = pathlib.Path("vendor/mol_opt")
paths = {"Prior.ckpt": "main/reinvent/data/Prior.ckpt",
         "Voc": "main/reinvent/data/Voc",
         "crossover.py": "main/graph_ga/crossover.py",
         "mutate.py": "main/graph_ga/mutate.py"}
want = json.load(open("vendor/checksums.json"))
bad = 0
for name, rel in paths.items():
    p = root / rel
    got = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "MISSING"
    ok = got == want[name]
    bad += not ok
    print(f"{'ok  ' if ok else 'BAD '} {name:<14} {got[:16]}")
print("all four match" if not bad else f"{bad} file(s) wrong -- re-transfer before running")
PY
```

Expected `Prior.ckpt` → `6fa349413b1ab701…`, which is the hash Phase 2 §7 recorded.

### 3d. Environment — do not reuse `environment.yml` verbatim

Use [`../tools/environment-linux-cluster.yml`](../tools/environment-linux-cluster.yml). It differs
from the repo's `environment.yml` deliberately:

- `environment.yml` is **generated from a frozen source and hand-corrected**. Regenerating it
  reintroduces `scikit-learn>=1.3`. Leave it alone.
- On Linux, PyTDC's `tiledbsoma` dependency generally has wheels (it has none on Windows, which is
  why the Windows env used `--no-deps`) — but installing it with deps can move numpy off 1.26.4.
  The cluster spec keeps `--no-deps` for that reason.
- `pytorch-cuda` must come from `nvidia-smi` on the target node, not the 12.6 of an RTX 4070 SUPER.
- `pandas<3` keeps the stack comparable with Phases 0–2 rather than with Phase 3's report script,
  which ran on 3.0.6.

**The pin that must not move:** `scikit-learn=1.2.2`. On ≥1.3 TDC's `drd2`/`jnk3` pickles load
without raising and return 0.0 for every molecule. The spec's header carries the tripwire command;
run it before trusting any number.

### 3e. Submitting

[`../tools/slurm_reproduce.sh`](../tools/slurm_reproduce.sh) generalises `scripts/slurm_phase0.sh`,
which only covered Phase 0:

```bash
sbatch tools/slurm_reproduce.sh 1     # Phase 1, GPU
sbatch tools/slurm_reproduce.sh 3     # Phase 3 -- will refuse, by design
```

It checks the scikit-learn pin and aborts before consuming the allocation if it slipped.

> [!IMPORTANT]
> **What reproduction can and cannot show.** Every phase ran 12 concurrent optimizations in one
> interpreter, and `set_all_seeds` sets **process-global** RNGs, so concurrent runs draw from each
> other's stream. A re-run reproduces the **distribution**, not the manifest — individual cells
> will not recover their recorded values. Every seed is still an honest independent draw and every
> bootstrap over seeds is still valid. No verdict depends on a single run. Full mechanism: the two
> `ADDENDUM-2026-11-22-reproducibility.md` files.

## 4. Summary

| want | GPU cluster? | status |
|---|---|---|
| The six blocks in `RUN_LIST.md` | **no** — CPU, minutes | ready to run now |
| Phase 3 Stage B | no — `graph_ga` only | refuses; stop condition fired correctly |
| Reproduce Phases 0/1/2 | yes | files ready: §3 + `tools/slurm_reproduce.sh` |
| **Budget ladder, 1k → 10k** | **yes, ~55 h, 1,620 runs** | **needs a design doc + frozen prereg first** |

If the cluster is sitting idle and you want it used, the budget ladder is the thing — and the next
artefact is a design document, not a sweep script.
