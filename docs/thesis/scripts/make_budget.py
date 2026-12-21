"""Attainment over the render budget, test split (6 patients, 300 episodes),
the viewer's model (v3c seed 1), old shell: median attainment of the search
warm-started from the policy and from its plan, and of the search from the
task's start, at 0 / 10 / 30 / 100 / 200 renders.

Source: docs/experiments/2026-11-29-scripts/thesis_runs.sh, step 1
(docs/thesis/scripts/budget_eval.py; out/thesis_runs/budget_test.txt,
2026-12-01). The 30 and 200 values reproduce the seed-1 test row of
docs/experiments/2026-10-19-task-v3.md exactly (0.67 / 0.79 / 0.88 / 0.92,
search from the start 0.70). Light theme.

    .venv/bin/python docs/thesis/scripts/make_budget.py
"""
import thesis_style as ts
import matplotlib.pyplot as plt

BUDGETS = [0, 10, 30, 100, 200]
SERIES = [("policy + planning, then search", [0.652, 0.732, 0.787, 0.894, 0.920], ts.BLUE, "o"),
          ("policy, then search", [0.467, 0.578, 0.670, 0.848, 0.878], ts.ORANGE, "s"),
          ("search from the start", [0.0, 0.084, 0.226, 0.502, 0.704], ts.GREEN, "D")]


def main():
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    x = [1 if b == 0 else b for b in BUDGETS]       # budget 0 drawn at 1 on the log axis
    for (label, values, colour, marker), nudge in zip(SERIES, (0.022, -0.022, 0.0)):
        ax.plot(x, values, color=colour, marker=marker, linewidth=2, label=label)
        ax.text(235, values[-1] + nudge, f"{values[-1]:.2f}", va="center", fontsize=8, color=colour)
    # 30 renders from the plan are level with 200 from the start
    plan30, cold200 = SERIES[0][1][2], SERIES[2][1][-1]
    ax.hlines(cold200, 30, 200, color=ts.MUTED, linestyle=(0, (2, 2)), linewidth=0.9, zorder=1)
    ax.annotate("30 from the plan $\\approx$ 200 from the start", (30, plan30), xytext=(4.5, 0.93), fontsize=7.4,
                color=ts.MUTED, arrowprops=dict(arrowstyle="-", color=ts.MUTED, linewidth=0.8))
    ax.set_xscale("log")
    ax.set_xticks(x, [str(b) for b in BUDGETS])
    ax.minorticks_off()
    ax.grid(axis="x", visible=False)
    ax.set_xlim(0.8, 320)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("renders spent on search (log scale)")
    ax.set_ylabel("median attainment (test)")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.27), fontsize=7.6)   # the empty corner below the warm curves
    ts.save(fig, "budget_curve.png")


if __name__ == "__main__":
    main()
