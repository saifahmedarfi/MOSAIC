# Submission checklist

Everything that must be true before this work is submitted anywhere. Ordered by how expensive the
mistake is to undo.

This file is itself in a public repository, so it names *locations*, never the contents it is
warning about. Open the files to see what they say.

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
The options that do not touch them:

1. **Make the repository private until the decision comes back, then make it public.** Recommended.
   One action, reversible, costs nothing, and solves the URL problem as well as the file problem.
   Reviewers who need the code get it through the venue's supplementary-material upload.
2. Submit to a venue that is not double-blind. A real option, but it should be a positioning
   decision, not a consequence of this.
3. Publish a separate anonymised mirror under a neutral account, and cite that. More work, and the
   commit history still has to be scrubbed.

Option 1 unless there is a reason not to.

**Also check:** the acknowledgements, funding and author blocks of the paper itself, and the PDF
metadata of anything uploaded. `docs/PAPER_DRAFT.md` currently carries no author line — that is
deliberate; add it only to the camera-ready.

---

## 2. Verifiability — Study 4's row is not yet independently checkable

§4 of `docs/PAPER_DRAFT.md` reports Study 4 from `Phase 3/PHASE3_RESULTS-TRANSCRIBED.md`, a
transcription of a PDF whose eight underlying run artefacts are **not in this repository**. Every
other number in the paper reproduces from committed data via `MOSAIC_final_analysis.ipynb`.

Until those artefacts are retrieved, that row is on the author's word alone. The commands are in
`docs/RUN_LIST.md`, Block 2. Do not submit without either retrieving them or marking the row as
transcribed in the paper's own text.

---

## 3. Open items from the paper

Carried from `docs/PAPER_DRAFT.md` § "Open before submission":

- [ ] Retrieve Study 4's eight run artefacts (`docs/RUN_LIST.md` Block 2).
- [ ] Run the PR #171 comparison on optimizer-produced molecules, not only the ZINC starting pool
      (`docs/RUN_LIST.md` Block 1b). The current §8 result is on the starting pool, and says so.
- [ ] Regenerate `Phase 2/PHASE2_RESULTS.pdf` from its corrected source. The existing PDF is
      untracked on purpose: it carries a retracted 9-of-9 claim.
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
