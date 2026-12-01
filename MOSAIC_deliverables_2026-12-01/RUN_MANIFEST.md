# Study 6 remote run — manifest

Generated 2026-12-01 13:24:07 by Ladder/remote/run_all_remote.sh

## Environment
```
host         SEAL-ECE
workers      4
torch        2.15.0+cu132
tdc          ?
sklearn      1.2.2
rdkit        2026.09.2
numpy        1.26.4
cuda         True NVIDIA GeForce RTX 2080 Ti
```

## Records per backbone
```
graph_ga           135/135
mol_ga             135/135
reinvent           135/135
augmented_memory   135/135
genetic_gfn        0/135
```

## Measured per-run wall-clock (from the records themselves)
```
augmented_memory   n=135  median=   290.1s  mean=   373.1s  total=  14.0 CPU-h
graph_ga           n=135  median=   743.7s  mean=  2399.9s  total=  90.0 CPU-h
mol_ga             n=135  median=   969.1s  mean=  1441.0s  total=  54.0 CPU-h
reinvent           n=135  median=   165.0s  mean=   707.7s  total=  26.5 CPU-h
```

## Verdicts
```
-- Ladder/ladder_analysis.json
   verdict: {'verdict': 'THEORY-FAILS', 'why': 'C_PAY: sign agreement 0.786 (threshold 0.80), bound violation rate 0.969 (threshold 0.05).', 'notes': ['135 missing and 0 errored cells, reported in `sweep_status`', 'backbones with no records at all: genetic_gfn']}
   matched_declared: False
   declared_modal_outcome: LADDER-NULL-PERSISTS
   C_RES.passed: True
   C_SHAPE.passed: False
   C_PAY.passed: False
   C_SCALE.passed: False
-- Ladder/payoff2_analysis.json
   verdict: PAYOFF-BOUND-FAILS
   study6_verdict_unchanged: THEORY-FAILS
   C_PAY2_PROSPECTIVE: evaluable=True passed=False rate=0.15384615384615385 n=13
```

## Stage logs
```
total 92
drwxrwxr-x 2 galib galib  4096 Dec  1 13:23 .
drwxrwxr-x 3 galib galib  4096 Dec  1 03:07 ..
-rw-rw-r-- 1 galib galib   741 Dec  1 13:23 analyze_ladder.log
-rw-rw-r-- 1 galib galib   964 Dec  1 13:23 analyze_payoff2.log
-rw-rw-r-- 1 galib galib 18294 Dec  1 13:23 augmented_memory.log
-rw-rw-r-- 1 galib galib  2150 Dec  1 13:23 genetic_gfn.log
-rw-rw-r-- 1 galib galib    47 Dec  1 13:23 ladder_report.log
-rw-rw-r-- 1 galib galib    49 Dec  1 13:23 make_figure.log
-rw-rw-r-- 1 galib galib   686 Dec  1 13:24 nbconvert.log
-rw-rw-r-- 1 galib galib 21328 Dec  1 09:52 reinvent.log
-rw-rw-r-- 1 galib galib  3804 Dec  1 13:23 test_ladder.log
-rw-rw-r-- 1 galib galib  2308 Dec  1 13:23 test_payoff2.log
```

Raw records are NOT in git (Ladder/.gitignore). They are the only copy of
the evidence; keep ladder_runs_raw.tar.gz until the write-up is finished.
