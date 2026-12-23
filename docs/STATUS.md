# Status — 2026-10-19, updated 2026-12-02

Snapshot after the switch to model-based RL, task v2 and v3, the instruction
parser work, planning through the learned model, and the second VR lab
session. Submission: end of February 2027 (freeze mid-January). The previous version of this file
(2026-10-14, SAC era, E1–E5) is in git history (`git show ab5be0b:docs/STATUS.md`);
its open problems are resolved or superseded as listed under "Since 10-14".

## In one paragraph

A model-based RL policy edits a label-scoped transfer function from a spoken
or typed instruction. On six held-out test patients (task v3, fixed
ceilings, 3 seeds) it closes about half the distance to the goal alone
(0.47–0.48), 0.62–0.65 when its answer is refined by planning through its
own learned model (no renders, ~0.2 s), 0.77–0.78 with 30 renders of search
on top — level with 200 renders of search from scratch (0.70, p = 0.14–0.9)
— and 0.90–0.92 with 200. Model-free SAC on the same task and render
budget answers 0.15–0.16 (0.22–0.30 with twice the budget), and its answer
is no better a start for search than the task start (+ 200: 0.69–0.77). The viewer
runs the same pipeline on desktop and in a standalone VR headset at 57–58 fps
head-on. On 92 further held-out patients (statistics over patients), the
frozen viewer model and a fresh three-seed retrain give the same picture:
policy 0.45–0.50, planning 0.61–0.65, planning + 30 0.73–0.77 (level with
search 200 from scratch, 0.74–0.75), planning + 200 0.91–0.93.

## Code cleanup (2026-11-08)

The repository now holds only the path the thesis uses: task v3, the
model-based policy (oneshot-v9), planning, search, the viewer, VR and
/collect (itself removed 2026-11-30 for /study). SAC, task v1/v2, the Slicer/MRI/synthetic volumes, the per-class
layer opacities and the scene logging are gone; tag `pre-refactor-2026-11-08`
has them. `rl/episodes.py` replaces the gymnasium environment and
`rl/evaluate.py` the old evaluation; checked against the previous code:
the evaluation (12 test episodes, every method incl. keep repair and colour
guard: 1080 values), the viewer (8 chained commands in all modes) and the
training data collection (with Dyna) come out bit-identical. ~13.7k -> ~8.4k
lines of Python; the tests went from 1323 (12 min, real scans) to 54 (30 s,
synthetic scans).

## Since 10-14

| Date | What | Write-up |
|---|---|---|
| 10-15 | VR lab session 1: custom WebGL2 ray marcher, vtk.js WebXR bugs fixed, 27–33 fps lit | `experiments/2026-10-15-vr-lab-session.md` |
| 10-15 | Diagnosis of the `relative` regression: 55 % of relative instructions unsolvable (class invisible at the start) | `experiments/2026-10-15-relative-diagnosis.md` |
| 10-16 | **Model-based RL replaces SAC**: learned renderer ensemble, policy trained through it, Dyna rounds; v1 0.23 vs SAC ≤ 0.09 (p = 7e-14) | `experiments/2026-10-16-overnight-results.md` |
| 10-17 | **Task v2**: visible-organ start, reachable targets, occluders may fade; 500-eval search ceiling 0.49 → 0.82. Policy 0.50 test, policy + 200 0.90. Viewer bug: residual actions had been applied as absolute | `experiments/2026-10-17-task-v2.md` |
| 10-18 | Instruction parser: rule grammar 40 → 100 % (dev), LLM 66 → 88 % exact on held-out phrases | `experiments/2026-10-18-instruction-parser.md` |
| 10-19 | **Task v3**: unlabelled shell at 0.2 opacity, brightness only for visible classes, show-only hides fully, renders were upside down (camera). 2–3× the on-screen change of v2 | `experiments/2026-10-19-task-v3.md` |
| 10-19 | **Ceiling fix** (found by rendering): soft tissue's ceiling was probed at full peak height only (0.2–2.3 % instead of 4–22 %); retrained (`out/rl_mb_v3c`); the val→test drop disappeared | same, "Debugging with renders" |
| 10-19 | **Planning through the learned model** at use time; viewer default (`POLICY_PLAN=1`); seed 1 of v3c ships | same, "Results after the ceiling fix" |
| 10-19 | VR lab session 2: 21–22 → 57–58 fps head-on, 84–88 rotating, same resolution; volume placed in front of the viewer; VR panel lists per-class changes | `experiments/2026-10-19-vr-lab-session.md` |
| 10-21 | VR lab session 3: 1 Hz panel upload was the head-motion stutter; adaptive controller fixed; surface-weighted lighting; dynamic volume resolution, sharp panel at `xrscale=1` | `experiments/2026-10-21-vr-lab-session.md` |
| 10-21 | **Voice lexicon** (`data/lexicon.json`): one vocabulary for Whisper's prompt, normalization of ASR errors, rule parser and LLM prompt/schema; hybrid parser (rule when every word is covered, else LLM); Whisper hallucination filter; per-class reset. Realistic set: rule parser held-out 58 → 94 % (phrases written by the developer) | `superpowers/specs/2026-10-21-voice-lexicon-design.md`, `superpowers/plans/2026-10-21-voice-lexicon.md` |
| 10-22 | Voice end to end over 36 scripted commands × 2 synthetic voices: 29 / 30 of 36 right; latency dominated by the 200-evaluation refine (3 s) | `experiments/2026-10-22-voice-e2e-run.md` |
| 10-23 | **Keep repair** + **two-stage answer**: unmentioned-class brightness drift 0.25 → 0.10 at equal attainment (plan + 200 + keep 0.89–0.91); first image after ~0.7 s (plan + keep, 0.66–0.71), final after ~3.8 s; "no visible change" hint from the render | `experiments/2026-10-23-keep-repair-and-refine-budget.md` |
| 11-13 | **Larger held-out splits**: `val_extra` (32) / `test_extra` (60) patients from the full TotalSegmentator v2; frozen v3c seed 1 evaluated once; statistics over patients | `experiments/2026-11-14-larger-held-out-splits.md` |
| 11-14 | **Fresh retrain** (`out/rl_mb_v3d`, Leipzig PC, 8 h 10): three new seeds reproduce v3c within ±0.04 on every arm of the extra splits | same |
| 11-15 | **Unlabelled shell without the lungs peak** (`transfer.UNLABELLED_PEAKS` = skeleton, soft; `static/tf_table.js`): unlabelled voxels at lung density are air (around the body, scanner field of view, bowel gas), and "show only lungs" / "more lungs" drew them as a blue box. A task change: "other" at the start 19 % → 16 % (ts_s0477). Frozen v3c seed 1, 120 paired val_extra episodes: no significant change (planning + 30 0.71 → 0.69, p = 0.26; planning + 200 0.91 → 0.87, p = 0.08, over patients; median paired difference ≈ 0). Every table above was scored with the old shell | this commit; parser fixes from the same session in `fbc8f21`, `e38bc31` |
| 11-28 | **SAC on task v3** (fair baseline: same episodes, action, 150k / 300k renders, 3 seeds): answer 0.15–0.16 / 0.22–0.30 vs model-based 0.47–0.48; + 200 renders 0.69–0.77 vs 0.88–0.92. **Frozen model on the new shell**, all splits: planning loses most (test_extra 0.63 → 0.55), planning + 30 falls behind search 200 from the start on test_extra (p = 0.033); thesis numbers stay old-shell, decision open. GPU evaluation: memory leak in `visibility.py` fixed (at most 4 models on the device) | `experiments/2026-11-28-sac-v3.md` |
| 11-29 | **Calibration study** built (`/study`, method of adjustment on render ladders from 4 val_extra patients + 1–5 ratings of finished answers); first finding while building: the liver's visibility saturates where the render barely shows it, so ladders are spaced by picture change | `experiments/2026-11-29-calibration-study.md` |
| 11-30 | **Cleanup**: `/collect`, the viewer's compare/sweep panel, one-off dataset tools and the stale COMMANDS.md removed (−2.3k lines) | git `1a321b9` |
| 12-01 | **Missing evaluations** (12 min on the 2080): budget curve on test 0/10/30/100/200 (plan + 30 0.79 vs search from the start 200 0.70; reproduces the old row), per-kind and per-patient tables, planning ablation on the final task (β = 3 better on val, 0.68 vs 0.64, p = 5e-4; defaults kept), training stages (the first Dyna round carries the gain). All in `main.tex` | `experiments/2026-12-01-thesis-runs.md` |
| 12-02 | **Command stress test** (`tools/command_stress.py`, 1620 commands on 4 patients + chains): parse 1560/1572 as expected, every scorable command moved the named class the right way, median 0.73 s. Found and fixed `goals.attainment` dividing by zero when the start already meets the goal (crashed the viewer's command in 10 of 12 chains). Renders inspected: strong increases fade occluders (body wall, skeleton) — see 5 | `out/command_stress/gallery.html`, git `914ffe0` |
| 10-23 | Occluders as keep-repair candidates: never changes the final answer — the goal itself asks for the occluder fade; left off | `experiments/2026-10-23-keep-repair-occluders.md` |

The 10-14 TODO list, item by item:

1. *Diagnose `relative`* — done (10-15); resolved by model-based RL and task v2 (relative, test, seed 1: policy 0.44, planning + 30 0.82).
2. *Hybrid routing* — superseded: every command runs policy → planning → search.
3. *VR adaptive sampling* — superseded by the custom ray marcher and the 10-19 levers.
4. *Scale RLHF collection* — **not done**; folded into the user study below.
5. *Held-out test split* — done for every result since 10-17.
6. *GPU / MPS* — MPS measured slower than CPU on the M1; everything stays on CPU (a full v3 pipeline is ~4 h). Cluster access exists (since 10-03) for multi-seed runs.

## Current setup

**Task (v3, `goals.use_task_version("v3")`).** Eight TotalSegmentator classes
plus unlabelled "other"; one peak per class, label-scoped shading,
unlabelled tissue at 0.2 opacity. Instructions: relative, absolute,
compound, show only, brightness. Per-class visibility measured on a fixed
grid (`visibility.py`); goals in log-visibility; attainment = share of the
start distance closed; class ceilings probed over peak heights 0.05–1.0;
occluders of a target may fade.

**Policy (`rl/model_based.py`, `rl/closed_loop.py`).** Five-MLP dynamics
ensemble on renders of random and policy edits (3000 + 3 × 1500 starts, 90
training patients); policy trained by backpropagating the exact goal
distance through it; three Dyna rounds, balanced closed-loop fine-tuning.
At use: planning (100 Adam steps, 16 restarts, β = 1) through the ensemble.
Checkpoint `out/rl_mb_v3c/clb_r3_seed1/checkpoint.pt`.

**Viewer (`server.py`, `static/`).** Voice (faster-whisper) or text → rule
or LLM parser → policy → planning → 200-evaluation search (~5 s) → vtk.js
on desktop, custom WebGL2 ray marcher in WebXR. Headset defaults: custom
renderer, `down=2`, `xrscale=0.8`, `fovstep=2`.

## Results (task v3, fixed ceilings, 300 episodes per split, seeds 0/1/2)

| | val | test |
|---|---|---|
| policy alone | 0.50 / 0.49 / 0.49 | 0.48 / 0.47 / 0.47 |
| + planning (0 renders) | 0.62 / 0.63 / 0.63 | 0.62 / 0.65 / 0.64 |
| + planning + 30 renders | 0.75 / 0.77 / 0.75 | 0.77 / 0.78 / 0.77 |
| + planning + 200 renders (viewer) | 0.89 / 0.90 / 0.90 | 0.91 / 0.92 / 0.90 |
| search from scratch, 200 | 0.75 | 0.70 |

On the larger splits (median over patients; v3c seed 1 / v3d seeds 0–2,
`experiments/2026-11-14-larger-held-out-splits.md`):

| | val_extra (32 patients) | test_extra (60 patients) |
|---|---|---|
| policy alone | 0.48 / 0.45–0.47 | 0.50 / 0.47–0.48 |
| + planning (0 renders) | 0.61 / 0.61–0.65 | 0.63 / 0.61–0.63 |
| + planning + 30 renders | 0.74 / 0.75–0.77 | 0.77 / 0.73–0.75 |
| + planning + 200 renders (viewer) | 0.93 / 0.92–0.93 | 0.91 / 0.91–0.92 |
| search from scratch, 200 | 0.74 | 0.75 |

Wilcoxon over patients, all four models: planning > policy (p ≤ 1.2e-5),
planning + 30 = search 200 from scratch (p = 0.19–0.8), planning + 200 >
search 200 (p ≤ 1.6e-6, 90–97 % of patients higher).

Paired Wilcoxon: planning > policy (p ≤ 2e-7), planning + 30 > policy + 30
(p ≤ 3e-5), planning + 30 = search 200 from scratch (p = 0.14–0.9). Weakest
kind: show only (planning + 30: 0.48–0.56). Earlier tasks (v1, v2) are
reported side by side in the experiment docs, never as one number improving
on another.

## Strengths

- **The core question has a clear answer:** RL can learn this — model-based
  yes, model-free no — on patients it has never seen, with paired tests over
  three seeds and a test split evaluated once.
- **Every task change is motivated by a measurement** (search ceilings, the
  image share of "other", the ceiling probe), and renders are inspected,
  which is how the ceiling bug was found.
- **A working end-to-end system**, voice to VR, with the frame rate measured
  on the headset rather than estimated.
- **Honest claims:** "level, not better" where the test says level.

## Weaknesses and risks

- **The objective is self-designed and not yet validated by people.** No
  user study or preference data on the current rendering; the 54 pilot
  pairs from 09-17 predate label-scoped rendering. This is the largest gap
  for the thesis.
- **Evaluation set:** 4 val / 6 test patients, CT only; the task was
  revised several times while looking at val. Since 11-13 also 32 + 60
  untouched patients from the full TotalSegmentator, which
  confirm every result -- still CT only, no breakdown by region or scanner yet.
- **Weak spots that renders show:** "increase X strongly" can stay timid
  (policy alone 0.14 on one liver case); "a bit more" can overshoot when the
  search clears an occluder; brightness on organs below ~2 % of the image is
  invisible even when scored 0.9+; occluders fade as a side effect —
  "a lot more lungs" removes the skeleton (2026-11-26, see Next 5).
- **Parser held-out sets written by the developer** (base and realistic,
  `data/parser_eval_realistic.json`) — optimistic until phrases from other
  people are tested; the LLM model choice (qwen2.5:7b vs qwen3.5:4b,
  gemma4:e4b, granite4:3b, compared 10-22 without them) waits on those.
- **Nothing from 10-21 to 10-23 has been tried in the headset**: two-stage
  answer, "Understood: …" / "no visible change" panel lines (long lines may
  be cut), voice path latency (extrapolated from loaded runs; the
  2026-11-26 speed-ups are unmeasured there too, see Next 3).
- **VR numbers come from one scan, one sitting**, and depend ~3× on the TF.
- **Drift accumulates over a session** (found 2026-10-22, live VR session on
  ts_s0477). Each policy step keeps unmentioned classes within
  `KEEP_TOLERANCE` (0.15) of *that step's* start, so a single step looks
  clean, but replaying seven commands drifted never-mentioned classes far
  beyond it: heart brightness −0.36 (renders black), vessels +0.46, the
  unlabelled shell +0.37 log-visibility (a bluish box with vertical streaks).
  The metric has no anchor to the session's origin, and later steps start
  from states the one-shot policy never trained on. Mitigation in progress:
  an inference-time keep repair (see Next).

## Next, in order

1. **Calibration study** (`/study`, `docs/experiments/2026-11-29-calibration-study.md`).
   5 participants, ~15 min each (38 trials; the page shows pre-rendered
   images, so no LLM is needed -- `make llm` matters for live viewer demos). Part 1 measures what "a bit / – / a lot /
   way more|less X", the absolute levels and brightness words mean on the
   task's scale (candidate values for `goals.VISIBILITY_STRENGTH` etc., no
   retraining needed); part 2 rates finished answers (viewer, search from the
   start, rule executor) against their attainment (RQ5). Pilot first, then
   `tools/analyse_calibration.py`. Replaces the pairwise `/collect` page
   (removed 2026-11-30, in the git history).
2. **Re-evaluate the frozen model with the measured values** (no training).
3. **Scripted VR benchmark** over 2–3 patients × 2 TFs with fixed placement.
   - **Voice latency in the headset, after the 2026-11-26 speed-ups**
     (branch `perf/voice-latency`). On the desktop (RTX 5080) a voice
     command now reaches its refined image in ~0.4 s from releasing Space,
     down from 1.1–2.6 s; the headset has not been measured since. It should
     gain without changes: every server-side gain applies to all clients,
     and the browser fix does too -- in XR, `refresh()` still runs
     `setTransferFunction` (viewer.js), whose 2304 one-by-one `addPoint`
     calls (each re-sorting all nodes) took ~1.1 s per image on the desktop
     CPU, likely several times that on the headset's, twice per command
     (fast + refined answer); it now sets the nodes in one call.
   - **Measure first**, headset on USB: `adb logcat | grep -E
     'voice-timing|viewer-timing'` (`asr`/`first`/`final` from releasing the
     trigger; `[viewer-timing]` the page's TF update + render).
   - **Only if `first`/`final` stay well above ~1 s** or `[viewer-timing]`
     is high: (a) leave the server's PNG (`image_b64`, ~250 KB base64, twice
     per command) out of responses to an XR client -- the headset receives
     and decodes it over Wi-Fi but never shows it; (b) skip building the
     vtk.js transfer function while in XR, where the custom ray marcher
     draws from its own 9×256 texture (vr_renderer.js); small after the
     `setNodes` fix.
   - **TODO: re-measure the viewer's transfer-function update on the
     desktop** (RTX 5080, `[viewer-timing]` in the browser console, warm
     median). Only the value before the `setNodes` fix exists (1130 ms per
     image), so the stage is missing from the thesis's latency table and
     plot (`tab:sys-latency`, `fig:sys-latency` in `main.tex`): add it to
     both.
4. **Remaining evaluation pieces:** budget curve, per-stage training
   ablation, per-patient table and the planning ablation are done
   (2026-12-01, in `main.tex`). Planning from a zero residual is level with
   planning from the policy on val (0.63 vs 0.64, p = 0.46) — the policy's
   value shows in the search from it (budget curve), not in the plan alone.
   Still open, optional:
   - **Behaviour cloning on v3c** (training run): same network and data
     budget, labels from 200-eval search. The only BC evidence is from the
     SAC era on v1.
   - Report wall-clock time next to render counts (planning ~0.2 s, about
     8 renders); cite DiffDVR in related work.
   - β = 3 for planning: better on val; adopting it means one test run.
5. **Multi-step sessions** (keep repair done 10-23, retraining optional):
   - *Keep repair (done):* the viewer default; report "policy + keep" and
     "plan + 200 + keep" next to the other arms
     (`experiments/2026-10-23-keep-repair-and-refine-budget.md`).
   - *Confirmed by the 2026-12-02 stress test on 4 patients:* "much more
     lungs", "also show the liver", "high opacity liver, low opacity lungs"
     erase the body wall and expose the skeleton. Not changed before the
     freeze (a task change); part 2 of the study shows how much it costs
     with people, and it is the discussion chapter's example.
   - *Open thesis decisions* (each changes every reported number):
     occluders at weight 0 let "more lungs" erase soft tissue completely —
     a reduced occluder weight instead
     (`experiments/2026-10-23-keep-repair-occluders.md`). The same rule
     erases the skeleton too (desktop session, 2026-11-26, ts_s0477): after
     "show only bones" → "add lungs and heart back" → "lungs less opaque,
     darken them", the voice command "Extremely increased opacity of lungs."
     parsed correctly (lungs / opacity / increase / strongly), but
     `find_occluders` returned {skeleton, other} (ribs and spine lie in front
     of the lungs), so `occlusion_aware` exempted both from the keep terms.
     The policy shrank the skeleton peak (width 319 → 10 HU, height 0.95 →
     0.28): skeleton 14.8 % → 0.3 % of the image, lungs 6.1 % → 12.4 %,
     distance 0.316 (do nothing) → 0.009. The objective is met, but a user
     asking for more lungs likely expects the ribs to stay. Options: a
     minimum hidden fraction or a higher `OCCLUDER_GAIN` before a class
     counts as an occluder; never exempt the skeleton (orientation context);
     an explicit override ("… but keep the bones"). Each changes the
     objective, so retrain or at least re-evaluate. Vessel goals exist
     only on "angiography" scans although e.g. `ts_s0477` is contrast-enhanced
     (vessels median 127 HU) — define contrast by measured vessel HU.
   - *Retraining (possible feature):* train on multi-step episodes (starts
     drawn from the policy's own earlier outputs, not only the task's start
     TF) and charge drift against the episode origin, with a smaller
     `KEEP_TOLERANCE` and a brightness keep term for the unlabelled shell
     ("other" is charged for visibility only today). Only if the keep repair
     does not close the gap -- it changes the objective, so every reported
     number would have to be re-run.
6. **Write the thesis** — skeleton with tables and figure briefs exists
   (Overleaf), plus an architecture overview figure (`docs/figures/arch.pdf`, made by `docs/figures/make_arch.py`).
7. Optional: start a ceiling-fix-style render audit for the remaining weak
   cases (strong increases, small-organ brightness).
