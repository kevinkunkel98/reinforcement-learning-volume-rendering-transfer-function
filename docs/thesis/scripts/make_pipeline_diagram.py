"""The pipeline diagram (Figure 5.1), drawn at the thesis text width so its
text prints at 7-8 pt (the README's wide draw.io layout shrank to ~4 pt).

Layout: training on top (data -> ensemble -> policy, Dyna loop back); use
below as a U: speech -> parser, down into policy -> planning -> search, up
into keep repair -> rendering.

Numbers: task v3 with fixed ceilings (v3c), test split (6 patients, 300
episodes), the median over the three seeds of each seed's median attainment
(docs/experiments/2026-10-19-task-v3.md, "Results after the ceiling fix"):
policy 0.48/0.47/0.47 -> 0.47, planning 0.62/0.65/0.64 -> 0.64,
+ 30 renders 0.77/0.78/0.77 -> 0.77, + 200 renders 0.91/0.92/0.90 -> 0.91,
search from the start 0.70.

    .venv/bin/python docs/thesis/scripts/make_pipeline_diagram.py
"""
import thesis_style as ts
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

POLICY, PLANNING, SEARCH30, SEARCH200, BASELINE = "0.47", "0.64", "0.77", "0.91", "0.70"
TEXT_WIDTH_IN = 6.1          # A4, 1.1 in margins: the figure is included at \linewidth
W, H = 100.0, 74.0           # drawing units; 1 unit = 0.061 in
BODY, TITLE, BIG = 7.4, 7.9, 12.5
TRAIN_FACE, USE_FACE = ts.PANEL, "#fbfcfd"


def panel(ax, x0, y0, x1, y1, title, face):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.2",
                                facecolor=face, edgecolor=ts.GRID, linewidth=0.9, zorder=0))
    ax.text(x0 + 1.5, y1 - 1.4, title, fontsize=8.4, fontweight="bold", va="top", color=ts.INK)


def box(ax, x0, y0, x1, y1, lines, rl=False, number=None, step=2.55):
    """`lines`: [(text, style)] with style in {"b", "", "i"}; `number`: large accent value below them."""
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.3",
                                facecolor=ts.BLUE_FILL if rl else ts.PAGE,
                                edgecolor=ts.BLUE if rl else ts.MUTED, linewidth=1.0, zorder=2))
    rows = len(lines) + (1.9 if number else 0)
    y = (y0 + y1) / 2 + (rows - 1) * step / 2
    for text, style in lines:
        ax.text((x0 + x1) / 2, y, text, ha="center", va="center", zorder=3, color=ts.INK,
                fontsize=TITLE if style == "b" else BODY,
                fontweight="bold" if style == "b" else "normal", fontstyle="italic" if style == "i" else "normal")
        y -= step
    if number:
        ax.text((x0 + x1) / 2, y - 1.0, number, ha="center", va="center", fontsize=BIG, fontweight="bold",
                color=ts.BLUE, zorder=3)
    return x0, y0, x1, y1


def arrow(ax, p, q, color=ts.MUTED, width=1.0, style="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, color=color, linewidth=width,
                                 linestyle=style, zorder=1, shrinkA=0, shrinkB=0))


def elbow(ax, points, color=ts.MUTED, width=1.0):
    """An orthogonal connector ending in an arrow head."""
    xs, ys = zip(*points)
    ax.plot(xs[:-1], ys[:-1], color=color, linewidth=width, zorder=1, solid_capstyle="butt")
    arrow(ax, points[-2], points[-1], color=color, width=width)


def label(ax, x, y, text, face, size=BODY, color=ts.INK):
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=color, zorder=4, linespacing=1.15,
            bbox=dict(facecolor=face, edgecolor="none", pad=0.8))


def main():
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, TEXT_WIDTH_IN * H / W))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # 1 · training
    panel(ax, 0.5, 47, 99.5, 73.5, "1 · Training (offline, once)", TRAIN_FACE)
    data = box(ax, 2.5, 55, 27.5, 68, [("Training data", "b"), ("TF variants → real renders", ""),
                                        ("→ visibility, brightness", "")])
    ens = box(ax, 35, 55, 60, 68, [("Ensemble surrogate", "b"), ("5 MLPs, differentiable", ""),
                                    ("a learned “renderer”", "i")], rl=True)
    pol = box(ax, 71, 55, 97.5, 68, [("Policy", "b"), ("instruction + state → edit", ""),
                                        ("trained through the model", "i")], rl=True)
    arrow(ax, (data[2], 61.5), (ens[0], 61.5))
    label(ax, 31.25, 64.3, "fits", TRAIN_FACE)
    arrow(ax, (ens[2], 61.5), (pol[0], 61.5), color=ts.BLUE, width=1.6)
    label(ax, 65.5, 64.3, "gradients", TRAIN_FACE, color=ts.BLUE)
    # Dyna: the policy's own proposals are rendered and added to the data
    dash = (0, (3, 2))
    ax.plot([84.25, 84.25, 15], [55, 50.5, 50.5], color=ts.MUTED, linestyle=dash, linewidth=0.9, zorder=1)
    arrow(ax, (15, 50.5), (15, 55), width=0.9)
    label(ax, 50, 50.5, "Dyna rounds: render the policy’s proposals, refit where the ensemble disagrees",
          TRAIN_FACE, size=6.9)

    # 2 · use, a U: inputs top left, the three answers in the middle row, output top right
    panel(ax, 0.5, 0.5, 99.5, 45, "2 · Use (per instruction)", USE_FACE)
    speech = box(ax, 2.5, 33, 22, 40.5, [("Speech / text", "b"), ("“more liver”", "i")])
    parser = box(ax, 26, 33, 46, 40.5, [("Parser", "b"), ("→ goal per organ", "")])
    keep = box(ax, 54, 33, 76, 40.5, [("Keep repair", "b"), ("+ colour guard", "")])
    rend = box(ax, 80, 33, 97.5, 40.5, [("Rendering", "b"), ("browser / VR", "")])
    p1 = box(ax, 2.5, 13, 31, 28, [("Policy", "b"), ("one forward pass", ""), ("0 renders", "")],
             rl=True, number=POLICY)
    p2 = box(ax, 35.5, 13, 64, 28, [("Planning", "b"), ("gradients through the model", ""),
                                    ("0 renders, $\\approx$0.1–0.2 s", "")], rl=True, number=PLANNING)
    p3 = box(ax, 68.5, 13, 97.5, 28, [("Search", "b"), ("hill climbing from the plan", ""),
                                      (f"30 renders → {SEARCH30}", "")], rl=True, number=f"200 → {SEARCH200}")
    arrow(ax, (speech[2], 36.75), (parser[0], 36.75))
    elbow(ax, [(36, parser[1]), (36, 30.5), (16.75, 30.5), (16.75, p1[3])])   # parser down into the policy
    arrow(ax, (p1[2], 20.5), (p2[0], 20.5), color=ts.BLUE, width=1.6)
    arrow(ax, (p2[2], 20.5), (p3[0], 20.5), color=ts.BLUE, width=1.6)
    elbow(ax, [(83, p3[3]), (83, 30.5), (65, 30.5), (65, keep[1])])           # search up into the repair
    arrow(ax, (keep[2], 36.75), (rend[0], 36.75))

    ax.text(2.5, 7.0, r"$\bf{Key\ result:}$" f" 30 renders from the plan ({SEARCH30}) are level with\n"
            f"200 renders of search from the start ({BASELINE}); paired Wilcoxon p = 0.14–0.9",
            fontsize=BODY, va="center", linespacing=1.35)
    ax.add_patch(FancyBboxPatch((68.5, 3), 29, 8, boxstyle="round,pad=0,rounding_size=1.0", facecolor=USE_FACE,
                                edgecolor=ts.GREEN, linewidth=1.0, linestyle=(0, (3, 2)), zorder=2))
    ax.text(83, 7.0, f"Baseline: search from the start\n(no RL), 200 renders → {BASELINE}", ha="center",
            va="center", fontsize=BODY, linespacing=1.3, zorder=3)
    ts.save(fig, "pipeline.png", dpi=300)


if __name__ == "__main__":
    main()
