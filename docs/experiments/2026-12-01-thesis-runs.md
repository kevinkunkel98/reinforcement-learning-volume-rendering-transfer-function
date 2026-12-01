# Missing thesis evaluations — 2026-12-01

`docs/experiments/2026-11-29-scripts/thesis_runs.sh`, RTX 2080 Super, 4 GPU
processes, 12 min in all. Old shell (skeleton, lungs, soft), as every
reported number. Outputs in `out/thesis_runs/`.

## 1. Budget curve, test (v3c seed 1, 300 episodes)

| renders | 0 | 10 | 30 | 100 | 200 |
|---|---|---|---|---|---|
| policy + planning, then search | 0.65 | 0.73 | 0.79 | 0.89 | 0.92 |
| policy, then search | 0.47 | 0.58 | 0.67 | 0.85 | 0.88 |
| search from the start | 0 | 0.08 | 0.23 | 0.50 | 0.70 |

Reproduces the seed-1 test row of `2026-10-19-task-v3.md` at 30 and 200
(0.67 / 0.79 / 0.88 / 0.92, cold 0.70). The same run gives the per-kind table
(matches the thesis table except relative + planning 0.69 instead of 0.70 and
show only + planning + 200 0.66 instead of 0.64 — the old values had no
recorded source) and the per-patient table (thesis appendix).

## 2. Planning ablation, val (v3c seed 1, final task)

| variant | median | p vs default |
|---|---|---|
| policy alone | 0.49 | 1e-10 |
| **planning** (100 steps, 16 restarts, β = 1) | **0.64** | – |
| better of policy and plan | 0.68 | – |
| from a no-op | 0.63 | 0.46 |
| 50 / 300 steps | 0.65 / 0.62 | 0.72 / 0.005 |
| β = 0.3 / 3 | 0.60 / 0.68 | 0.014 / 5e-4 |
| 64 restarts | 0.64 | 0.22 |

More steps exploit the model; a **stronger disagreement penalty (β = 3)
is better on val** (+0.04, p = 5e-4). β = 1 was chosen before the ceiling
fix. Not changed: the reported test numbers and the viewer keep β = 1 (a
change would be a val-selected setting, to be tested once on test).

## 3. Training stages, val (v3d seed 0)

| stage | policy | + planning | p vs previous |
|---|---|---|---|
| round 0 (random data) | 0.31 | 0.27 | – |
| round 1 + closed loop | 0.48 | 0.61 | 3e-10 |
| round 2 + closed loop | 0.48 | 0.60 | 0.38 |
| round 3 + balanced closed loop | 0.49 | 0.62 | 0.31 |

Nearly all the gain comes from the first Dyna round with closed-loop
fine-tuning; rounds 2 and 3 do not change the policy significantly. After
round 0 planning *hurts* (0.31 → 0.27): a model fitted on random edits only
is exploited. v3c's stage checkpoints are not kept, hence v3d.
