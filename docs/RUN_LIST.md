# What to run on the Windows box, and what to send back

> [!IMPORTANT]
> **Status as of 2026-11-29 — most of this list is now closed from the Linux box.**
>
> | block | what | status |
> |---|---|---|
> | 1 | isomer oracle version check | **DONE** (Linux) — see `docs/NOVELTY_CHECK.md` §5.1 |
> | 1b | the same check on optimizer-produced molecules | **CLOSED DIFFERENTLY** — see below |
> | 2 | Phase 3 artefacts + `analysis/` scripts | **DONE** except the three pilot logs |
> | 3 | environment manifest | **still needs the Windows box** |
> | 4 | regenerate the Phase 2 PDF | **DONE** (Linux) — `tools/render_report_pdf.py` |
> | 5 | Phase 2 logs | **still needs the Windows box** |
> | 6 | the stray root pre-registration | **VERIFIED a duplicate**; left in place |
>
> **What is genuinely still blocked on the Windows box:**
> 1. `logs/phase3_pilot_*.log` — the three Study 4 pilot logs. They exist nowhere
>    else; `logs/` is not on the Linux box at all. Needs `git add -f` (the root
>    `.gitignore` excludes `logs/` and re-includes only Phases 0–2).
> 2. `Phase 2/logs/` — if that directory exists on that machine.
> 3. `tools/collect_env_manifest.py` — one command, records pandas and PyTDC.
>
> Nothing else. Items 1–3 are provenance, not results: no verdict depends on them.
>
> **Block 1b, closed differently.** It asked for the molecules Phase 0's runs
> produced. Those records are gitignored and are not on this machine, so they
> cannot be recovered — and re-running Phase 0 would not reproduce them either.
> The question behind the block is a *mechanism* claim, and that was answered
> instead with fresh optimizer populations under Phase 0's own configuration:
> `tools/generate_optimizer_population.py`, 9,305 molecules, 1,944 above 0.4.
> The divergence is far worse than on ZINC (overall ρ 0.769 / 0.701 against ZINC's
> 0.993 / 0.972; top-10 ρ **−0.408** on `isomers_c7h8n2o2`). See
> `docs/NOVELTY_CHECK.md` §5.2. If the original molecules ever turn up, running
> the same tool on them would still be worth doing, but the mechanism is settled.
>
> **Block 6, verified.** Root `preregistration.json` (5,087 B) and
> `Phase 0/preregistration.json` (5,177 B) have **identical parsed content** and
> the **same inner `_sha256`** (`fca4982097668bd9…`), which recomputes correctly
> from the root file's own content. They differ only in whitespace. It is a true
> duplicate and is safe to remove — but it is untracked and harmless, so it has
> been left alone rather than deleted on an agent's initiative.


**For:** the machine that produced every result (Windows 11, env `lce`, PyTDC 1.1.15).
Nothing here re-runs a sweep, changes a frozen file, or touches a pre-registration.

Everything is ordered by value. **Block 1 is the one that matters** — it settles a verified threat
to the project's load-bearing result. Blocks 2–3 make Phase 3 auditable. Blocks 4–6 are cleanup.

First, get these scripts:

```powershell
cd <repo>
git pull
```

---

## Block 1 — Does TDC PR #171 move Phase 0's flip? ★ run this first

**Why this is first.** I verified against the TDC repository directly:

- **PR #171**, merged **2022-08-26**, title *"fix two bugs in zaleplon_mpo: 1. addH (add hydrogen
  atom when evaluating isomer function); 2. smiles2formula"*. It added `Chem.AddHs(test_mol)`
  inside `Isomer_scoring.__call__` and shipped in **PyTDC ≥ 0.3.7**.
- `Phase 0/preregistration.json` pre-registers the `isomer` cluster as **`isomers_c7h8n2o2`** and
  **`isomers_c9h10n2o2pf2cl`**, with winning settings **`explore_low`** vs **`explore_mid`**.
  That contrast *is* the flip that produced `PARTIAL`.
- **Both are PR-#171-affected.** So is `sitagliptin_mpo`. PMO's published numbers came from
  **0.3.6** (pre-fix); you ran **1.1.15** (post-fix).

**The lucky part:** the PR kept the old behaviour under `_prev` names, so **both versions are
callable from your existing install.** You do not need PyTDC 0.3.6 — which the literature reports
is hard to install anyway.

> [!NOTE]
> **Block 1 is DONE as of 2026-11-29 — I ran it on the Linux box.** PR #171 is verified against the
> TDC repository and divergence is measured on 2000 ZINC-250k molecules. Result and interpretation:
> [`NOVELTY_CHECK.md`](NOVELTY_CHECK.md) §5.1. Raw output:
> `Phase 3/isomer_oracle_version_check-zinc-stratified.json`.
>
> Headline: aggregate Spearman is 0.993/0.972, but over the **top-10 molecules AUC-top-10
> integrates** the versions differ on 100% of molecules, mean |Δ| 0.458/0.585, Spearman 0.185/0.211.
> Internal comparisons unaffected; PMO comparability void for these oracles.
>
> **What is still needed from you is only the molecules your runs produced** — see Block 1b. ZINC is
> the starting pool; the optimized population is not represented in it.
>
> <details><summary>The minimal environment that worked (no GPU, no conda, ~2 min)</summary>
>
> The PR-#171 oracles do **not** include `drd2`/`jnk3`/`gsk3b`, so the `scikit-learn=1.2.2` hazard
> is not in play and no pinned sklearn is needed. Six things had to be fixed, in this order:
>
> ```bash
> python3.12 -m venv ~/tdccheck && cd ~/tdccheck
> bin/pip install rdkit pandas requests tqdm fuzzywuzzy networkx huggingface_hub
> bin/pip install "numpy==1.26.4" "pandas<3" "scipy<1.14"   # PyTDC 1.1.15 needs numpy<2
> bin/pip install "setuptools<81"        # newer setuptools dropped pkg_resources
> bin/pip install --no-deps PyTDC        # --no-deps: avoids tiledbsoma and numpy upgrades
> ```
>
> Then the patch Phase 0 also needed — TDC's `chem_utils/oracle/oracle.py:24` does
> `from rdkit.six import iteritems`, and modern RDKit has no `rdkit.six`, which TDC re-raises as a
> misleading *"Please install rdkit"*. Create `<site-packages>/rdkit/six.py`:
>
> ```python
> def iteritems(d, **kw): return iter(d.items(**kw))
> def itervalues(d, **kw): return iter(d.values(**kw))
> def iterkeys(d, **kw): return iter(d.keys(**kw))
> ```
>
> `pip install PyTDC` resolves to **1.1.15**, the version every phase ran on.
> </details>

If you want to reproduce it in the real `lce` env:

```powershell
conda run --no-capture-output -n lce python tools\check_isomer_oracle_versions.py
conda run --no-capture-output -n lce python tools\stratified_oracle_divergence.py --smiles-file data\zinc_pool.txt --label "ZINC pool, Windows env"
```

**Then run it on your own molecules**, which is the test that actually counts — those are the
molecules whose scores drove the flip:

```powershell
conda run --no-capture-output -n lce python tools\check_isomer_oracle_versions.py --smiles-file <your_smiles.txt> --limit 2000
```

**Send me:** the console table, and `Phase 3/isomer_oracle_version_check.json`.

**How I'll read it.** `frac_differ ≈ 0` means the version change does not touch your molecules and
the threat is cosmetic — one disclosure line and done. `frac_differ > 0` means Phase 0's
isomer-cluster scores are version-contingent, and the flip has to be reported as specific to the
post-fix oracles. Either answer is publishable; not knowing is not.

### Block 1b — if you don't have a SMILES file handy

I need one line of your run-record format to write the extractor correctly:

```powershell
conda run --no-capture-output -n lce python -c "import json,glob; f=sorted(glob.glob('results/runs_phase0/**/*.json',recursive=True))[0]; d=json.load(open(f)); print(f); print(list(d.keys())); print({k:(str(v)[:120]) for k,v in d.items()})"
```

**Send me that output** and I'll write the SMILES extractor. Failing that, point `--smiles-file` at
your ZINC-250k file — less targeted, still decisive on the mechanism.

---

## Block 2 — The eight Phase 3 artefacts

Everything the PDF's appendix cites is absent from the repo. Until these land, Phase 3's result
cannot be verified by anyone, including me.

First confirm the hashes match the PDF's inventory:

```powershell
conda run --no-capture-output -n lce python -c "import hashlib,glob,os; [print(f'{os.path.getsize(p):>8}  {hashlib.sha256(open(p,\"rb\").read()).hexdigest()[:16]}  {p}') for p in ['Phase 3/phase3_analysis.json','Phase 3/phase3_pilot.json','Phase 3/phase3_reproduction_gate.json','Phase 3/PHASE3_RESULTS.md']+sorted(glob.glob('logs/phase3_pilot_*.log'))+sorted(glob.glob('Phase 3/analysis/*.py')) if os.path.exists(p)]"
```

Expected from the PDF: `phase3_analysis.json` 2.6 KB `d3d9f999…`, `phase3_pilot.json` 920 B
`faddcf71…`, `phase3_reproduction_gate.json` 354 B `215795f6…`, `PHASE3_RESULTS.md` 3.0 KB
`731c7868…`. **If a hash differs, tell me before committing** — it means the file changed after the
PDF was made, and the PDF is then a report of something else.

> [!WARNING]
> **`.gitignore` excludes root `logs/`.** It re-includes `Phase 0/logs/`, `Phase 1/logs/` and
> `Phase 2/logs/` — but **not Phase 3's**, and the pilot logs live at `logs/phase3_pilot_*.log`.
> A plain `git add` will skip them silently. The `-f` below is required, not optional.

```powershell
git add "Phase 3/phase3_analysis.json" "Phase 3/phase3_pilot.json" "Phase 3/phase3_reproduction_gate.json" "Phase 3/PHASE3_RESULTS.md"
git add "Phase 3/analysis/"
git add -f logs/phase3_pilot_20261123_023743.log logs/phase3_pilot_20261123_025936.log logs/phase3_pilot_20261123_031653.log
git status --short
git commit -m "Phase 3: add the run artefacts, analysis scripts and pilot logs"
git push
```

**Note `Phase 3/analysis/` is not in the repo at all** — not the directory, not `phase3_report.py`,
and per the PDF's own text there is also a `phase3_analysis.py` and a `phase3_figures.py`. Those are
part of the apparatus and have never been committed. They need to go up with the data.

---

## Block 3 — One environment record

Phase 2 §7 omits **pandas** and records PyTDC only in prose; Phase 3's report says pandas 3.0.6,
which can't be compared against anything. One file fixes it:

```powershell
conda run --no-capture-output -n lce python tools\collect_env_manifest.py
git add "Phase 3/env_manifest.json"
git commit -m "Phase 3: record the full environment, including pandas and PyTDC"
git push
```

**Send me:** the markdown table it prints. It goes straight into the write-up.

---

## Block 4 — Regenerate the Phase 2 PDF

`Phase 2/PHASE2_RESULTS.pdf` is untracked because it predates the corrections and **still asserts
the retracted novelty claim** (the 9-of-9 that is really 1-of-1). I can't regenerate it here — no
`pandoc` or `weasyprint` on the Linux box, and forcing it through LaTeX would produce a document
that looks nothing like the original.

Run whatever made it the first time. If that was a `phase2_report.py` alongside Phase 3's:

```powershell
conda run --no-capture-output -n lce python "Phase 2\analysis\phase2_report.py"
```

**If you don't remember what made it, just tell me** — and send the first page of the current PDF.
I'll work out the generator from the layout.

---

## Block 5 — Phase 2 logs

`.gitignore` already re-includes `Phase 2/logs/`, so this one needs no `-f`:

```powershell
if (Test-Path "Phase 2\logs") { git add "Phase 2/logs/"; git commit -m "Phase 2: add the sweep logs"; git push } else { echo "no Phase 2/logs on this machine" }
```

---

## Block 6 — The stray root pre-registration

`preregistration.json` sits untracked at the repo root with the same sha256 as
`Phase 0/preregistration.json` but different bytes. Two copies of a frozen rule is how provenance
gets muddled. **Confirm before deleting** — check it really is a duplicate:

```powershell
conda run --no-capture-output -n lce python -c "import hashlib,json; a=open('preregistration.json','rb').read(); b=open('Phase 0/preregistration.json','rb').read(); print('root  bytes',len(a),hashlib.sha256(a).hexdigest()[:16]); print('phase0 bytes',len(b),hashlib.sha256(b).hexdigest()[:16]); print('inner _sha256 equal:', json.loads(a).get('_sha256')==json.loads(b).get('_sha256'))"
```

**Send me that** and I'll tell you whether it is safe to remove. Don't delete it on a guess.

---

## What I do NOT need

- **A Phase 3 Stage B sweep.** The stop condition fired correctly. Resolving δ_P = 0.019 would take
  ≈1,666 seeds/cell ≈ 44,975 runs, and the literature already reports the direction Phase 3 was
  testing. Do not spend this.
- **Phase 3 Tasks 3, 6, 7.** They finish machinery for a comparison that is largely prior art and
  that the design has already declined to run.
- **Raw `results/runs_*` trees.** Deliberately gitignored and large. The manifests and analysis
  JSONs carry what the write-up needs — except the molecules for Block 1, which is why 1b asks for
  an extract rather than the tree.

## Summary

| block | what | effort | why |
|---|---|---|---|
| **1** | isomer oracle version check | ~5 min | settles a verified threat to the flip |
| 1b | one run record's keys | seconds | lets me write the SMILES extractor |
| 2 | 8 artefacts + `analysis/` scripts | ~5 min | makes Phase 3 auditable at all |
| 3 | environment manifest | ~1 min | closes the pandas/PyTDC gap |
| 4 | regenerate Phase 2 PDF | ~5 min | current one carries a retracted claim |
| 5 | Phase 2 logs | ~1 min | completeness |
| 6 | check the stray prereg | seconds | provenance hygiene |

After Blocks 1–3 are pushed, `git pull` here and I can verify the transcription against the real
artefacts, fold the version-check result into the threats section, and the write-up is unblocked.
