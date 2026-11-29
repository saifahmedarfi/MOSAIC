#!/usr/bin/env python
"""Assemble every Phase 3 output into one PDF.

    Phase 3/PHASE3_RESULTS.md    the report source
    Phase 3/PHASE3_RESULTS.html  pandoc render (images resolve relative to Phase 3/)
    Phase 3/PHASE3_RESULTS.pdf   Chrome headless print

Same pipeline that produced PHASE2_RESULTS.pdf (its metadata says Skia/PDF, i.e. a
Chrome print of an HTML render). pandoc has no LaTeX engine in this environment, so
the HTML hop is not optional.

Numbers come only from `Phase 3/phase3_analysis.json`. Where a stage has not run, the
report says so rather than leaving a gap the reader might fill in. The appendix
inventories every artifact with its size and sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(os.environ.get("LCE_ROOT", Path(__file__).resolve().parents[2])).resolve()
PHASE3 = ROOT / "Phase 3"
AN_PATH = PHASE3 / "phase3_analysis.json"
MD = PHASE3 / "PHASE3_RESULTS.md"
HTML = PHASE3 / "PHASE3_RESULTS.html"
PDF = PHASE3 / "PHASE3_RESULTS.pdf"

FIGURES = ["phase3_arms_by_metric.png", "phase3_per_oracle_arms.png",
           "phase3_criterionF_fidelity.png", "phase3_criteria_PQ.png",
           "phase3_sweep_execution.png"]
CSVS = ["phase3_run_manifest.csv", "phase3_cells.csv", "phase3_frame.csv"]
JSONS = ["phase3_analysis.json", "phase3_pilot.json", "phase3_reproduction_gate.json",
         "preregistration_phase3.json"]

CSS = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: "Segoe UI", Helvetica, Arial, sans-serif; font-size: 10.5pt;
       line-height: 1.45; color: #111; max-width: 100%; }
h1 { font-size: 20pt; border-bottom: 2px solid #333; padding-bottom: 4px; }
h2 { font-size: 14pt; margin-top: 1.6em; border-bottom: 1px solid #bbb; }
h3 { font-size: 11.5pt; margin-top: 1.2em; }
code, pre { font-family: Consolas, "Courier New", monospace; font-size: 9pt; }
pre { background: #f6f6f6; padding: 8px; border-left: 3px solid #ccc;
      white-space: pre-wrap; word-wrap: break-word; }
table { border-collapse: collapse; font-size: 8.8pt; margin: 0.8em 0; }
th, td { border: 1px solid #ccc; padding: 3px 6px; text-align: left; }
th { background: #eee; }
img { max-width: 100%; height: auto; page-break-inside: avoid; }
blockquote { border-left: 3px solid #d33; margin-left: 0; padding-left: 10px; color: #700; }
.missing { color: #a00; font-weight: bold; }
"""


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def human(n: int) -> str:
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024 or u == "GB":
            return f"{n:.0f} {u}" if u == "B" else f"{n:.1f} {u}"
        n /= 1024.0


def csv_table(p: Path, limit: int = 25) -> str:
    """A markdown table of the first `limit` rows, honestly truncated."""
    try:
        import pandas as pd
        df = pd.read_csv(p)
    except Exception as e:
        return f"\n*could not read {p.name}: {e}*\n"
    head = df.head(limit)
    out = [f"\n*{p.name} — {len(df)} row(s), {len(df.columns)} column(s)"
           f"{f'; first {limit} shown' if len(df) > limit else ''}*\n",
           "| " + " | ".join(str(c) for c in head.columns) + " |",
           "|" + "---|" * len(head.columns)]
    for r in head.itertuples(index=False):
        out.append("| " + " | ".join("" if v is None else str(v) for v in r) + " |")
    return "\n".join(out) + "\n"


def build_markdown(an: dict | None) -> str:
    L: list = []
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    L.append("# Phase 3 — Pareto-Front Selection vs Scalarized Selection: Results\n")
    L.append(f"*Generated {stamp} by `Phase 3/analysis/phase3_report.py`. Every number below "
             f"is read from `phase3_analysis.json`; nothing is recomputed in this script.*\n")

    if an is None:
        L.append("> **No analysis file.** `Phase 3/phase3_analysis.json` does not exist, so "
                 "this report has no numbers to show. Run `phase3_analysis.py` after a sweep.\n")
        return "\n".join(L)

    blocked = an.get("blocked_on") or []
    if blocked:
        L.append("## Status: incomplete\n")
        L.append("This phase did not run to a verdict. What blocked it, verbatim from the "
                 "analysis output:\n")
        for b in blocked:
            L.append(f"- {b}")
        L.append("")

    # ------------------------------------------------------------- 1. summary
    L.append("## 1. What exists\n")
    L.append(f"- records on disk: **{an.get('n_records', 0)}** "
             f"({an.get('n_ok', 0)} ok, {an.get('n_error', 0)} error)")
    L.append(f"- rows in the analysis frame: **{an.get('n_rows', 0)}**")
    L.append(f"- arms present: {', '.join(an.get('arms_present') or ['none'])}")
    if an.get("missing_arms"):
        L.append(f"- <span class=\"missing\">arms missing: "
                 f"{', '.join(an['missing_arms'])}</span>")
    L.append(f"- oracles present: {len(an.get('oracles_present') or [])}")
    if an.get("wall_clock_s"):
        L.append(f"- summed run wall clock: {an['wall_clock_s'] / 3600:.2f} h")
    L.append("")

    # --------------------------------------------------------- 2. the rule
    pr = an.get("prereg", {})
    L.append("## 2. The pre-registered rule\n")
    L.append("| field | value |\n|---|---|")
    for k in ("status", "sha256", "delta_p", "eps_q", "seeds", "budget", "setting",
              "declared_modal_outcome"):
        L.append(f"| `{k}` | {pr.get(k)} |")
    L.append("")
    if pr.get("status") != "verified":
        L.append(f"> The pre-registration is **{pr.get('status')}**. A Stage B result is only "
                 f"interpretable against a frozen rule committed before the runs existed.\n")
    m = an.get("metrics", {})
    L.append(f"Metrics: `{'`, `'.join(m.get('names', []))}` "
             f"(sha256 `{(m.get('sha256') or '')[:16]}...`), "
             f"F bound ±{m.get('f_bound')}, n_boot {m.get('n_boot')}.\n")

    # ------------------------------------------------------------- 3. gates
    L.append("## 3. Gates\n")
    g = an.get("reproduction_gate")
    if g:
        surv = g.get("surviving", [])
        L.append(f"Reproduction gate: **{len(surv)} oracle(s) surviving**, "
                 f"`enough={g.get('enough')}`, components sha256 "
                 f"`{(g.get('components_sha256') or '')[:16]}...`\n")
        if surv:
            L.append("Surviving: " + ", ".join(f"`{o}`" for o in surv) + "\n")
        exc = g.get("excluded") or {}
        if exc:
            L.append("Excluded:\n")
            for o, why in sorted(exc.items()):
                L.append(f"- `{o}`: {why}")
            L.append("")
    else:
        L.append("<span class=\"missing\">The reproduction gate has not run.</span>\n")

    # ------------------------------------------------------------- 4. pilot
    L.append("## 4. Stage A — the pilot\n")
    p = an.get("pilot")
    if p:
        L.append("| field | value |\n|---|---|")
        for k in ("resolvable", "exploratory", "delta_p", "seeds", "seed_ruling"):
            if k in p:
                L.append(f"| `{k}` | {p[k]} |")
        L.append("")
        L.append("`eps_q` is fixed by spec section 6.2 and is **not** a pilot output.\n")
    else:
        L.append("<span class=\"missing\">Stage A has not run</span>, so `delta_p` has no "
                 "source and criteria P and Q have no threshold.\n")

    # ---------------------------------------------------------- 5. criteria
    L.append("## 5. Criteria\n")
    CF, CP, CQ = an.get("criterion_F"), an.get("criterion_P"), an.get("criterion_Q")
    L.append("### Criterion F — reimplementation fidelity (halting)\n")
    if CF:
        L.append(f"`passes={CF.get('passes')}`, width {CF.get('width')}, "
                 f"bound ±{CF.get('bound')}\n")
        L.append("| metric | CI low | CI high | inside |\n|---|---|---|---|")
        for k, r in (CF.get("per_metric") or {}).items():
            L.append(f"| `{k}` | {r['lo']:+.4f} | {r['hi']:+.4f} | {r['inside']} |")
        L.append("")
        if not CF.get("passes"):
            L.append("> Criterion F failed. The reimplemented loop does not reproduce "
                     "vendored `graph_ga` distributionally, so the treatment/control "
                     "contrast is not interpretable and the verdict is `REFUSED`.\n")
    else:
        L.append("<span class=\"missing\">Not evaluated</span> — needs `anchor` and "
                 "`control` rows.\n")

    for name, c, extra in (("P", CP, "hypervolume: treatment − control ≥ delta_p"),
                           ("Q", CQ, "auc_top10: control − treatment ≤ eps_q")):
        L.append(f"### Criterion {name} — {extra}\n")
        if c:
            L.append(f"`diff={c['diff']:+.4f}`, `rate={c['rate']:.4f}` "
                     f"(threshold {c.get('threshold')}), `passes={c.get('passes')}`, "
                     f"draws scored {c.get('draws_scored')}/{c.get('n_boot')}, "
                     f"oracles {c.get('n_oracles')}\n")
        else:
            L.append("<span class=\"missing\">Not evaluated.</span>\n")

    ho = an.get("held_out")
    if ho:
        L.append("### Held-out oracles\n")
        L.append(f"{ho['n_rows']} row(s): P `passes={ho['P'].get('passes')}` "
                 f"(diff {ho['P']['diff']:+.4f}), Q `passes={ho['Q'].get('passes')}` "
                 f"(diff {ho['Q']['diff']:+.4f})\n")

    # ----------------------------------------------------------- 6. verdict
    L.append("## 6. Verdict\n")
    V = an.get("verdict")
    if V:
        L.append(f"**{V.get('verdict')}**\n")
        L.append(f"{V.get('consequence')}\n")
        L.append(f"- arms checked: {V.get('arms_checked')}")
        L.append(f"- missing arms: {V.get('missing_arms')}")
        L.append(f"- unexpected arms: {V.get('unexpected_arms')}")
        L.append(f"- declared modal outcome, in advance: "
                 f"`{pr.get('declared_modal_outcome')}`\n")
    else:
        L.append("<span class=\"missing\">No verdict.</span> A verdict needs Stage B rows "
                 "for all three arms and a frozen `delta_p`. Reporting one without those "
                 "would be reporting a number no command produced.\n")

    # ----------------------------------------------------------- 7. arm means
    if an.get("arm_means"):
        L.append("## 7. Per-arm means\n")
        names = list(m.get("names", []))
        L.append("| arm | " + " | ".join(f"`{n}`" for n in names) + " |")
        L.append("|---|" + "---|" * len(names))
        for a, vals in an["arm_means"].items():
            L.append(f"| `{a}` | " + " | ".join(f"{vals.get(n, float('nan')):.4f}"
                                                for n in names) + " |")
        L.append("")

    # -------------------------------------------------------------- errors
    errs = an.get("errors") or []
    if errs:
        L.append("## 8. Failed runs\n")
        L.append(f"{len(errs)} record(s) with `status != ok`. First 20:\n")
        L.append("| oracle | arm | seed | error |\n|---|---|---|---|")
        for e in errs[:20]:
            L.append(f"| {e.get('oracle')} | {e.get('arm')} | {e.get('seed')} | "
                     f"`{str(e.get('error'))[:120]}` |")
        L.append("")

    # ------------------------------------------------------------- figures
    L.append("## 9. Figures\n")
    present = [f for f in FIGURES if (PHASE3 / f).exists()]
    if present:
        for f in present:
            L.append(f"### {f}\n")
            L.append(f"![{f}]({f})\n")
    else:
        L.append("<span class=\"missing\">No figures.</span> Run `phase3_figures.py`.\n")

    # ---------------------------------------------------------------- data
    L.append("## 10. Data tables\n")
    any_csv = False
    for c in CSVS:
        p = PHASE3 / c
        if p.exists():
            any_csv = True
            L.append(f"### {c}\n")
            L.append(csv_table(p))
    if not any_csv:
        L.append("<span class=\"missing\">No CSVs.</span> Run `phase3_analysis.py`.\n")

    # ----------------------------------------------------------- environment
    e = an.get("environment", {})
    L.append("## 11. Environment\n")
    L.append("| component | version |\n|---|---|")
    for k in ("python", "platform", "numpy", "pandas", "sklearn"):
        L.append(f"| {k} | {e.get(k)} |")
    L.append("")
    if e.get("sklearn") and e["sklearn"] != "1.2.2":
        L.append("> `scikit-learn` is not the pinned 1.2.2. On ≥ 1.3 TDC's `drd2`/`jnk3` "
                 "pickles load without raising and score 0.0 for every molecule.\n")

    # ------------------------------------------------------------ inventory
    L.append("## Appendix — artifact inventory\n")
    L.append("| file | size | sha256 |\n|---|---|---|")
    for name in JSONS + CSVS + FIGURES + ["PHASE3_RESULTS.md"]:
        p = PHASE3 / name
        if p.exists():
            L.append(f"| `Phase 3/{name}` | {human(p.stat().st_size)} | "
                     f"`{sha256_file(p)[:16]}...` |")
    runs = ROOT / "results" / "runs_phase3"
    if runs.exists():
        rs = list(runs.glob("*.json"))
        L.append(f"| `results/runs_phase3/*.json` | {len(rs)} file(s), "
                 f"{human(sum(p.stat().st_size for p in rs))} | per-run records |")
    logs = sorted((ROOT / "logs").glob("phase3_*.log")) if (ROOT / "logs").exists() else []
    for p in logs[-5:]:
        L.append(f"| `logs/{p.name}` | {human(p.stat().st_size)} | run log |")
    L.append("")
    return "\n".join(L)


def find_browser() -> Path | None:
    for c in (r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"):
        if Path(c).exists():
            return Path(c)
    for n in ("chrome", "msedge", "chromium"):
        w = shutil.which(n)
        if w:
            return Path(w)
    return None


def main() -> int:
    an = json.loads(AN_PATH.read_text()) if AN_PATH.exists() else None
    if an is None:
        print(f"  warning: {AN_PATH.name} missing -- the report will say so and show no numbers")

    MD.write_text(build_markdown(an), encoding="utf-8")
    print(f"  wrote Phase 3/{MD.name}  ({human(MD.stat().st_size)})")

    pandoc = shutil.which("pandoc") or str(Path(sys.prefix) / "Library" / "bin" / "pandoc.exe")
    if not Path(pandoc).exists():
        print("  BLOCKED: pandoc not found; cannot render HTML or PDF. The Markdown stands.")
        return 1

    css = PHASE3 / "_report.css"
    css.write_text(CSS, encoding="utf-8")
    cmd = [pandoc, str(MD), "-f", "gfm+raw_html", "-t", "html5", "-s",
           "--metadata", "title=Phase 3 - Pareto-Front Selection: Results",
           "-c", css.name, "-o", str(HTML)]
    rc = subprocess.call(cmd, cwd=str(PHASE3))
    if rc != 0:
        print(f"  BLOCKED: pandoc exited {rc}")
        return rc
    print(f"  wrote Phase 3/{HTML.name}  ({human(HTML.stat().st_size)})")

    browser = find_browser()
    if browser is None:
        print("  BLOCKED: no Chrome/Edge found; PDF not produced. The HTML stands.")
        return 1

    # A temp profile: a headless run against the live default profile fails when the
    # user already has the browser open.
    with tempfile.TemporaryDirectory() as prof:
        cmd = [str(browser), "--headless", "--disable-gpu", "--no-sandbox",
               f"--user-data-dir={prof}", "--no-pdf-header-footer",
               "--virtual-time-budget=20000",
               f"--print-to-pdf={PDF}", HTML.as_uri()]
        rc = subprocess.call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if rc != 0 or not PDF.exists():
        print(f"  BLOCKED: browser exited {rc}; no PDF. The HTML stands.")
        return rc or 1
    print(f"  wrote Phase 3/{PDF.name}  ({human(PDF.stat().st_size)})")
    print(f"\n  report: {PDF}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
