# Calibration study — design and protocol (2026-11-29)

What do people mean by "a bit less bone", "less bone", "a lot less bone",
"way less bone"? The task turns each word into a fixed number
(`goals.VISIBILITY_STRENGTH` 0.15 / 0.3 / 0.6 log10, `ABSOLUTE_LEVEL`
0.1 / 0.4 / 0.8 of the ceiling, `BRIGHTNESS_STRENGTH` 0.1 / 0.2 / 0.4), chosen
by the author. This study measures them, and checks whether the attainment
of finished answers agrees with how people judge them (RQ5).

The policy reads the goal as numbers (`rl.episodes.build_observation`), so
values measured here can replace the constants **without retraining**, as
long as they stay inside the trained range (|change| ≤ 1.0).

Written-up protocol for the supervisors (thesis layout, with screenshots):
`docs/calibration-study/calibration-study.pdf` (source `calibration-study.tex`,
compile with `tectonic calibration-study.tex` in that folder).

## Design

Five participants, about 15 minutes each (38 trials; shortened from 66
trials / ~30 min on 2026-12-04, commit `46b53fa`), one sitting, a desktop
screen. Code: `calibration.py` (plan, logging), `static/study.{html,js}`
(page at `/study`), `tools/make_calibration_study.py` (renders),
`tools/analyse_calibration.py` (summary).

**Images.** Four patients from `val_extra`: new TotalSegmentator v2 CTs,
never used in training. Classes large enough to judge: bone, liver, soft
tissue (kidneys reach about 1 % of the image at most). Start: a task start
drawn as episodes are, the draw in which these classes show best. Viewer
camera and the viewer's shell (skeleton, soft).

**Part 1, method of adjustment (29 trials, ~9 min).** Start image left, the
instruction above, a slider that steps the right image through a ladder of
renders in which only the named class changes: its peak height (visibility)
or its colour (brightness). The participant stops where the image matches.
- relative: 4 words × more/less × 2 = 16; the start leaves at least 8
  steps in the asked direction;
- absolute: low / medium / high × 1 = 3;
- brightness: a bit / – / a lot × brighten/darken = 6;
- 2 practice trials first, 2 trials repeated at the end (test-retest).
The slider never starts on the start image. Stored: the *measured* change of
the chosen render (log10 visibility, share of the ceiling, or brightness),
and whether the pick sits at a ladder end (censored).

**Part 2, ratings (9 trials, ~2 min).** Start, instruction (the task's sampler)
and one finished answer: the viewer's (policy + planning + 200 renders),
search from the start (200), or the rule executor, 3 each. "How well does
the right image follow the instruction?" 1–5. The answer's attainment is
stored, never shown.

## Ladders are spaced by the picture, not by the metric

First finding while building it (ts_s0046): the liver's visibility reaches
80 % of its maximum at peak height 0.01, where the render barely shows it;
from there to a solid liver the measure moves by less than 0.1 log10. A ladder
in equal log steps put 14 of 16 rungs on near-identical images. So each
ladder is a sweep of 80 renders cut into 21 rungs of equal mean pixel change
(`calibration.even_steps`); rows still store the measured value.

This matters beyond the study: where the measure saturates, "a lot more
liver" is close to unreachable on the task's scale although the image can
still change a lot. If participants' picks for "more" cluster in this flat
part, the change they want is small in log10 but large on screen — a
finding for the discussion of the objective (Section 8.2), not something
the constants alone can fix.

## Running a session

1. `.venv/bin/python -m tools.make_calibration_study` once (~10 min, GPU);
   writes `out/study/` (manifest + images). Re-running replaces the images:
   do not re-run once responses exist.
2. `make run`, open `http://<host>:8000/study` on the participant's screen.
3. Give each participant a code (P01, P02 …). The same code always gets
   the same trials; a reload resumes where it stopped.
4. Before starting: one sentence of context ("you will tell a 3D viewer how
   to change a CT rendering"), no hint about the numbers. Note role
   (radiologist / clinician / student / other) and VR/CT experience on
   paper next to the code. Session: briefing 2 min, part 1 9 min, part 2
   2 min, debrief 2 min (which words were hard to set).
5. Before a session: `make llm` is not needed (the study uses pre-rendered
   images), but nothing else heavy on the GPU while the viewer runs.
6. After: `.venv/bin/python -m tools.analyse_calibration`.

## Analysis

- Per word and direction: median of the participants' medians, bootstrap
  95 % CI over participants, share censored. Compare with the current value.
- Distinct levels? If "a bit" and the bare word overlap, two levels are
  enough; if "way" sits clearly above "a lot", add a fourth level (parser
  lexicon: "extremely", "way", "completely" map to strongly today).
- Asymmetry more vs. less.
- Log scale: Spearman between start visibility and |change| — near zero
  means a word is a constant factor, as the task assumes.
- Test-retest: median |difference| of the repeated trials.
- Part 2: mean rating per source; Spearman(rating, attainment).

## Using the result in the thesis

Main tables stay on the current values (frozen). Additional: the measured
values, the frozen model re-evaluated with them (no training, a few hours on
the GPU), and the viewer switched to them. Report the saturation finding with
the ladders as figure.
