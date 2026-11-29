#!/usr/bin/env python
"""Regenerate optimizer-produced molecules on the PR-#171 isomer oracles.

WHY THIS EXISTS. `docs/RUN_LIST.md` Block 1b asks the Windows box for the
molecules Phase 0's runs produced, so the PR-#171 divergence can be measured on
the population that actually drove the flip rather than on ZINC. Those run
records (`results/runs/`) are gitignored and are not on this machine, so the
original molecules cannot be recovered here.

What CAN be done here is the thing the question is really about. The mechanism
claim is: an optimizer climbs into the score regime where the two oracle versions
disagree, so the version change is not cosmetic for AUC-top-10. That claim is
testable with FRESH optimizer populations, generated under Phase 0's own
configuration, on the same two pre-registered isomer oracles.

This is NOT a reconstruction of Phase 0's runs and must never be reported as one.
It is a new, clearly-labelled measurement of the same mechanism. The molecules
differ from Phase 0's; the regime they occupy is the point.

    python tools/generate_optimizer_population.py --out data/optimizer_pop.txt
    python tools/stratified_oracle_divergence.py --smiles-file data/optimizer_pop.txt \
        --label "optimizer-produced, graph_ga, Phase 0 config"
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Ladder"))

import ladder_lib as L          # noqa: E402

# Phase 0 pre-registered these two as its `isomer` cluster, and the flip that
# produced PARTIAL was explore_low vs explore_mid on them.
ORACLES = ["isomers_c7h8n2o2", "isomers_c9h10n2o2pf2cl"]
SETTINGS = ["explore_low", "explore_mid"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracles", nargs="+", default=ORACLES)
    ap.add_argument("--settings", nargs="+", default=SETTINGS)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--budget", type=int, default=1000,
                    help="Phase 0's budget; do not change without saying so")
    ap.add_argument("--backbone", default="graph_ga")
    ap.add_argument("--out", default=str(ROOT / "data" / "optimizer_population.txt"))
    ap.add_argument("--meta", default=str(ROOT / "Phase 3" /
                                          "optimizer_population_provenance.json"))
    args = ap.parse_args()

    P0 = L.p0()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seen: dict[str, float] = {}
    runs = []
    t0 = time.time()
    for oracle_name in args.oracles:
        for setting in args.settings:
            for seed in range(args.seeds):
                orc = P0.make_oracle(oracle_name, budget=args.budget, freq_log=10)
                t = time.time()
                res = L.run_backbone_ladder(args.backbone, orc, setting, seed)
                for smi, (score, _idx) in orc.mol_buffer.items():
                    # keep the highest score seen for a molecule across runs; the
                    # oracle is deterministic, so this only matters for dedupe
                    if smi not in seen or score > seen[smi]:
                        seen[smi] = float(score)
                runs.append({
                    "oracle": oracle_name, "backbone": args.backbone,
                    "setting": setting, "seed": seed, "budget": args.budget,
                    "n_calls": len(orc), "auc_top10": res["auc_top10"],
                    "top10_mean": res["top10_mean"],
                    "wall_s": round(time.time() - t, 1),
                })
                print(f"  {oracle_name:24s} {setting:12s} seed{seed} "
                      f"calls={len(orc):5d} auc={res['auc_top10']:.4f} "
                      f"top10={res['top10_mean']:.4f}  ({time.time()-t:.0f}s)", flush=True)

    ordered = sorted(seen.items(), key=lambda kv: kv[1], reverse=True)
    out_path.write_text("\n".join(s for s, _ in ordered) + "\n", encoding="utf-8")

    meta = {
        "what": "molecules produced and scored by an optimizer on the two "
                "pre-registered isomer oracles",
        "not_what": "NOT a reconstruction of Phase 0's runs. Phase 0's run records are "
                    "not on this machine. These are fresh runs under Phase 0's "
                    "configuration, used to test the mechanism, not to re-derive the "
                    "original numbers.",
        "backbone": args.backbone, "budget": args.budget,
        "oracles": args.oracles, "settings": args.settings,
        "seeds": list(range(args.seeds)),
        "n_unique_molecules": len(ordered),
        "score_range": [ordered[-1][1], ordered[0][1]] if ordered else None,
        "n_above_0.2": sum(1 for _, v in ordered if v > 0.2),
        "n_above_0.4": sum(1 for _, v in ordered if v > 0.4),
        "runs": runs,
        "wall_s_total": round(time.time() - t0, 1),
        "smiles_file": str(out_path.relative_to(ROOT)),
    }
    Path(args.meta).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(f"\nwrote {out_path.relative_to(ROOT)}  ({len(ordered)} unique molecules)")
    print(f"  scores {ordered[-1][1]:.4f} .. {ordered[0][1]:.4f}; "
          f"{meta['n_above_0.2']} above 0.2, {meta['n_above_0.4']} above 0.4")
    print(f"wrote {Path(args.meta).relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
