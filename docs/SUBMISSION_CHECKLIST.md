# Submission checklist

Everything that must be true before this work is submitted anywhere. Ordered by how expensive the
mistake is to undo.

This file is itself in a public repository, so it names *locations*, never the contents it is
warning about. Open the files to see what they say.

---

## 0. Study 6 — what must be true before its numbers are quoted

Added 2026-11-29. The budget ladder (`Ladder/`) introduces the project's only piece
of theory, so it carries claims that are easy to overstate.

- [ ] **Do not claim budget-charged selection as novel.** It is not. arXiv 2605.04954
      already deducts feature cost from the same evaluation budget. What is new is the
      closed-form condition and the shape corollary. The honest framing is in
      `docs/NOVELTY_CHECK.md` §6.1, including that the same paper found the OPPOSITE
      sign in continuous black-box optimization — which is the interesting part.
- [ ] **Credit Bouthillier et al.** for variance decomposition in benchmarks before
      claiming anything about the resolution floor. §6.4.
- [ ] **Never report C_RES as "we found nothing."** The test is low-powered by
      construction. The claim is "nothing above this measured threshold was
      detectable, here is the threshold, and here is the oracle count that would be
      needed." If a draft ever states the null without the threshold beside it, the
      claim has drifted.
- [ ] **Check the degenerate-contrast count.** `mol_ga`'s 500-molecule starting
      population makes the three settings identical at the lowest rungs. Those
      contrasts are marked degenerate and must never be counted as nulls.
- [ ] **Say which backbones were measured.** Any backbone with an incomplete grid is
      excluded by the analysis and reported as excluded; the paper must carry that
      forward rather than implying five backbones were run.
- [ ] **`genetic_gfn` was never run**, and the adapter in `Ladder/remote/` was never
      executed. Both facts are in writing in the code and must stay in the write-up.
- [ ] **The §2.5 optimizer molecules are not Phase 0's molecules.** Fresh runs under
      Phase 0's configuration. `Phase 3/optimizer_population_provenance.json`.
- [ ] **Mol GA is a reimplementation**, not the authors' code.

---

## 1. Anonymity — do this first, it is the only irreversible one

**This repository is public and its URL contains the author's GitHub username.**

Two tracked files carry an author line, an institution and a named target venue:

| file | where |
|---|---|
| `src/phase0_source.py` | the Part 0 header block |
| `Phase 0/landscape_phase0.ipynb` | cell 0 (markdown), and cell 70 in full |

Cell 70 is an entire section of venue-strategy discussion — what reviewers at the named venue will
like and dislike, and a fallback venue. `landscape_phase0.ipynb` is generated from
`phase0_source.py`, so the two always agree.

If the paper cites this repository — and a paper whose contribution is enforced pre-registration
almost certainly will — a double-blind submission is de-anonymised twice over: by the file contents
and by the repository URL itself.

**Both files are on the project's never-modify list, so this cannot be fixed by editing them.**

**The decision taken: the repository stays public.** What makes that safe is that the paper must
not point at it.

- [ ] **No repository URL anywhere in the submitted manuscript** — no link, no footnote, no "code
      available at", not in the abstract, not in a figure caption.
- [ ] **Code goes in as supplementary material** through the venue's own upload, which is not part
      of the blinded PDF. Reviewers get everything.
- [ ] Add the link to the camera-ready **after** the decision, not before.

A public repository that merely exists is normally tolerated, on the same footing as a preprint;
what breaks the blind is the paper handing reviewers the link. Confirm the exact wording in the
venue's own policy when the call for papers opens, since this is the one item here that depends on
a rule we do not control.

**Also check:** the acknowledgements, funding and author blocks of the paper itself, and the PDF
metadata of anything uploaded. `docs/PAPER_DRAFT.md` currently carries no author line — that is
deliberate; add it only to the camera-ready.

---

## 2. Verifiability — resolved

Study 4's and Study 5's artefacts are now committed and hash-verified against their own reports'
inventories (15/15 for Study 5, 3/3 JSONs for Study 4, plus the rule file itself). Every number in
the paper now reads from committed data.

Two residual gaps, neither load-bearing:

- The three Study 4 pilot logs did not come across. Nothing in the paper depends on them.
- Study 5's internal rule digest cannot be recomputed here, because the code that defines its rule
  is not in the repository. The rule file and all data artefacts do match their inventory hashes.
  Recorded as threat 14 rather than smoothed over.


---

## 3. Open items from the paper

Carried from `docs/PAPER_DRAFT.md` § "Open before submission":

- [x] Study 4's and Study 5's artefacts retrieved, hash-verified and committed.
- [ ] Run the PR #171 comparison on optimizer-produced molecules, not only the ZINC starting pool
      (`docs/RUN_LIST.md` Block 1b). The current §8 result is on the starting pool, and says so.
- [ ] Regenerate `Phase 2/PHASE2_RESULTS.pdf` from its corrected source. The existing PDF is
      untracked on purpose: it carries a retracted 9-of-9 claim.
- [ ] Retrieve the three Study 4 pilot logs (`logs/phase3_pilot_*.log`). Optional — nothing in
      the paper depends on them, and `.gitignore` will silently skip them, so they need `git add -f`.
- [x] Study numbering decided — Study 1–4, with the proposal mapping table in `docs/PAPER_DRAFT.md` §4.

---

## 4. Claims to re-read with a cold eye

Each of these was wrong at some point during this project and was corrected. They are the places to
look hardest before submission, because a reader who finds one will not believe the rest.

- **Any power or resolution claim.** Three separate power errors were made and caught here. The
  resolution floor `1.645·sqrt(2/(n_seeds·n_oracles))` does not contain the oracle budget, and it
  omits between-oracle variance, which is ~86% of the total for `auc_top10`. §6 states both.
- **Aggregate correlations.** §8's near-perfect aggregate Spearman is an artefact of the ~96% of
  molecules scoring near zero. The top-ten figure is the real one. This exact mistake was made
  twice before stratification caught it.
- **`diversity` as the headline.** It survives Holm and is consistently signed, but it is an
  exploratory statistic chosen after seeing the data, and §5 says so in its first line. That
  caveat must survive editing.
- **Verdict language.** `REFUSED` is not a null result and `no verdict` is not a negative one.
  Study 3 and Study 4 produced neither evidence for nor against the premise.

---

## 5. Before the repository goes public (or public again)

- [ ] Grep every tracked file for the author name, the institution and the venue name (fill the
      terms in yourself; they are deliberately not written here):
      `git ls-files -z | xargs -0 grep -lI -E '<venue>|<institution>|<author>'`
      It must return only the two Phase 0 files named in §1 — nothing new has been added.
- [ ] No API keys, tokens or absolute home-directory paths in tracked files.
- [ ] `preregistration.json` at the repository root stays untracked. It is a verified duplicate of
      `Phase 0/preregistration.json`; two copies of a frozen rule is one too many.
