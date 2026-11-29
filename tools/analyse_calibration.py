"""Summarise the calibration study (`calibration.py`): what each word means
in the task's units, against the values in `goals.py`.

Statistics are over participants: each participant's median per cell first,
then the median of those with a bootstrap 95 % CI. Picks at the end of a
ladder are censored (the participant may have wanted more than the ladder
had); their share is reported per cell.

    .venv/bin/python -m tools.analyse_calibration [out/study/responses.jsonl]
"""
import collections
import json
import sys

import numpy as np

import calibration
import goals

BOOTSTRAP = 5000


def load(path):
    with open(path, encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    return [r for r in rows if not r.get("practice")]


def over_participants(rows, value, rng):
    """(median, ci_low, ci_high, participants) of per-participant medians."""
    per = collections.defaultdict(list)
    for row in rows:
        per[row["participant"]].append(value(row))
    medians = np.array([np.median(v) for v in per.values()])
    if len(medians) == 0:
        return float("nan"), float("nan"), float("nan"), 0
    boot = [np.median(rng.choice(medians, len(medians))) for _ in range(BOOTSTRAP)]
    return float(np.median(medians)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)), len(medians)


def line(label, stats, censored, current):
    median, low, high, n = stats
    now = "" if current is None else f"   now {current:+.2f}"
    return f"  {label:<26} {median:+.2f} [{low:+.2f}, {high:+.2f}]  n={n}  at ladder end {censored:.0%}{now}"


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else calibration.RESPONSES_PATH
    rows = load(path)
    rng = np.random.default_rng(0)
    adjust = [r for r in rows if r["part"] == "adjust" and "repeat_of" not in r]
    print(f"{len(rows)} answers from {len({r['participant'] for r in rows})} participants ({path})\n")

    print("Relative instructions: chosen change in log10 visibility (goals.VISIBILITY_STRENGTH)")
    for strength in calibration.STRENGTHS:
        for direction, sign in (("increase", 1), ("decrease", -1)):
            cell = [r for r in adjust if r["kind"] == "relative" and r["strength"] == strength
                    and r["direction"] == direction]
            if cell:
                censored = np.mean([r["at_end"] is not None for r in cell])
                current = goals.VISIBILITY_STRENGTH.get(strength)
                print(line(f"{strength} {direction}", over_participants(cell, lambda r: r["change"], rng),
                           censored, None if current is None else sign * current))
        both = [r for r in adjust if r["kind"] == "relative" and r["strength"] == strength]
        if both:
            print(line(f"{strength}, |change| pooled", over_participants(both, lambda r: abs(r["change"]), rng),
                       np.mean([r["at_end"] is not None for r in both]), goals.VISIBILITY_STRENGTH.get(strength)))

    print("\nAbsolute levels: chosen share of the class's ceiling (goals.ABSOLUTE_LEVEL)")
    for level in calibration.LEVELS:
        cell = [r for r in adjust if r["kind"] == "absolute" and r["level"] == level]
        if cell:
            print(line(level, over_participants(cell, lambda r: r["share_of_ceiling"], rng),
                       np.mean([r["at_end"] is not None for r in cell]), goals.ABSOLUTE_LEVEL[level]))

    print("\nBrightness: chosen change in brightness (goals.BRIGHTNESS_STRENGTH)")
    for strength in calibration.BRIGHT_STRENGTHS:
        for direction, sign in (("increase", 1), ("decrease", -1)):
            cell = [r for r in adjust if r["kind"] == "brightness" and r["strength"] == strength
                    and r["direction"] == direction]
            if cell:
                print(line(f"{strength} {direction}", over_participants(cell, lambda r: r["change"], rng),
                           np.mean([r["at_end"] is not None for r in cell]),
                           sign * goals.BRIGHTNESS_STRENGTH[strength]))

    by_trial = {(r["participant"], r["trial"]): r for r in rows}
    repeats = [(r, by_trial.get((r["participant"], r["repeat_of"]))) for r in rows if "repeat_of" in r]
    pairs = [(a["change"], b["change"]) for a, b in repeats if b is not None]
    if pairs:
        diffs = [abs(a - b) for a, b in pairs]
        print(f"\nTest-retest (same trial twice): median |difference| {np.median(diffs):.2f} log10, n={len(pairs)}")

    # Is the log scale right? The chosen change should not depend on where the class started.
    rel = [r for r in adjust if r["kind"] == "relative"]
    if len(rel) > 3:
        start = np.array([r["start_log_vis"] for r in rel])
        size = np.array([abs(r["change"]) for r in rel])
        print(f"Log-scale check: Spearman(start visibility, |change|) = {_spearman(start, size):+.2f} "
              f"(near 0: the same word means the same factor at any level)")

    rated = [r for r in rows if r["part"] == "rate"]
    if rated:
        print("\nRatings (1-5): mean per source, and agreement with attainment")
        for source in sorted({r["source"] for r in rated}):
            cell = [r["rating_value"] for r in rated if r["source"] == source]
            att = [r["attainment"] for r in rated if r["source"] == source]
            print(f"  {source:<12} rating {np.mean(cell):.2f}  median attainment {np.median(att):.2f}  n={len(cell)}")
        print(f"  Spearman(rating, attainment) = "
              f"{_spearman([r['attainment'] for r in rated], [r['rating_value'] for r in rated]):+.2f}")


def _ranks(values):
    """Ranks with ties averaged (a 1-5 scale is mostly ties)."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values))
    ranks[order] = np.arange(len(values), dtype=float)
    for value in np.unique(values):
        tied = values == value
        ranks[tied] = ranks[tied].mean()
    return ranks


def _spearman(x, y):
    rx, ry = _ranks(x), _ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


if __name__ == "__main__":
    main()
