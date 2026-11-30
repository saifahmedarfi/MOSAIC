# Study 6 evidence archive

`ladder_runs_graph_ga_mol_ga.tar.gz` — the 270 completed run records for
`graph_ga` and `mol_ga` (135 each), 207 MB uncompressed, 46 MB here.

**Why this is in git when `Ladder/runs/` is gitignored.** The ignore rule is
right: the live records directory would reach ~450 MB at five backbones, and
bulk data does not belong in a working tree's history. But a fresh clone then
has *no* baseline, and a GPU operator who runs only the remaining backbones
produces an analysis that cannot be compared against the two that are finished.
That cost more than 46 MB of history. The ignore rule stands for `runs/`; this
is one compressed archive, added deliberately, not a reversal of it.

Unpack before running the analysis anywhere other than the machine the sweeps
ran on:

```bash
tar xzf Ladder/evidence/ladder_runs_graph_ga_mol_ga.tar.gz -C .
ls Ladder/runs/ | grep -c graph_ga    # expect 135
ls Ladder/runs/ | grep -c mol_ga      # expect 135
```

Each record holds the full 10,000-call buffer as `(smiles, score, call_index)`
triples, which is what lets every ladder budget be recomputed by truncation
instead of re-run. `tests/test_ladder.py` asserts that truncation equals a real
run to `1e-10`.

These are the only copy of the raw evidence for the two completed backbones.
