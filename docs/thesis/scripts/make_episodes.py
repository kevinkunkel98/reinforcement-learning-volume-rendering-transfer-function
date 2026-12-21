"""Figure 7.3 (two figures): rendered test episodes, start | policy | + planning
| + planning + 200 renders, with each answer's attainment.

Model: the viewer's frozen v3c seed 1 (models/v3c_seed1), test split (the 300
fixed episodes of `rl.episodes.fixed_episodes`), the shell the reported
numbers were scored with (skeleton, lungs and soft peaks), and the answers
`rl.evaluate.evaluate_episode` scores: no keep repair or colour guard.

Selection rule, stated in the captions:
- episodes_random.png: one episode per instruction kind, drawn at random
  (numpy seed 0) from that kind's test episodes;
- episodes_failures.png: per kind, the episode with the lowest attainment
  after planning + 200 renders.

Scoring all 300 episodes takes a few minutes with visibility on the GPU; the
scores are cached in out/thesis/episodes_scores.json.

    .venv/bin/python docs/thesis/scripts/make_episodes.py
"""
import json
import os
import textwrap

import thesis_style as ts  # noqa: F401  (sets the working directory and style first)
import transfer

transfer.UNLABELLED_PEAKS = ("skeleton", "lungs", "soft")   # the shell of the reported numbers

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import render as render_module  # noqa: E402
import scans  # noqa: E402
import visibility  # noqa: E402
from rl import model_based  # noqa: E402
from rl.search import hill_climb  # noqa: E402
from rl.episodes import fixed_episodes, policy_metadata  # noqa: E402
from rl.evaluate import REFINE_INITIAL_STEP, planned  # noqa: E402

CHECKPOINT = "models/v3c_seed1/checkpoint.pt"
SPLIT, EPISODES = "test", 300
KINDS = ["relative", "absolute", "compound", "show_only", "brightness"]
KIND_NAMES = {"show_only": "show only"}
CACHE = "out/thesis/episodes_scores.json"
COLUMNS = ["start", "policy", "+ planning", "+ planning\n+ 200 renders"]


def answers(policy, episode):
    """[start, policy, planned, planned + 200] parameters, as `evaluate_episode` computes them."""
    action, _ = policy.predict(episode.observation())
    policy_params = episode.params_for(action)
    plan_params = episode.params_for(planned(policy, episode, action))
    warm = hill_climb(episode.model, plan_params, episode.instruction, evaluations=200,
                      initial_step=REFINE_INITIAL_STEP, reference_params=episode.start_params)
    if episode.attainment(warm) <= episode.attainment(plan_params):
        warm = plan_params              # the search keeps the plan unless it improves on it
    return [episode.start_params, policy_params, plan_params, warm]


def scores(policy, episodes):
    if os.path.exists(CACHE):
        return json.load(open(CACHE))
    rows = []
    for i, episode in enumerate(episodes):
        params = answers(policy, episode)
        rows.append({"i": i, "kind": episode.kind, "volume": episode.volume,
                     "text": str(episode.instruction.get("text", "")),
                     "attainment": [episode.attainment(p) for p in params[1:]]})
        if i % 25 == 0:
            print(f"[episodes] scored {i + 1}/{len(episodes)}", flush=True)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    json.dump(rows, open(CACHE, "w"))
    return rows


def pick(rows):
    rng = np.random.default_rng(0)
    random, failures = [], []
    for kind in KINDS:
        of_kind = [r for r in rows if r["kind"] == kind]
        random.append(of_kind[int(rng.integers(len(of_kind)))]["i"])
        failures.append(min(of_kind, key=lambda r: r["attainment"][2])["i"])
    return random, failures


def render_rows(policy, episodes, indices):
    out, loaded = [], {}
    for i in indices:
        episode = episodes[i]
        if episode.volume not in loaded:
            volume, spacing = scans.load_volume(episode.volume)
            labels = scans.load_labels(episode.volume)
            bounds = render_module.frame_bounds(volume, transfer.default_params(), spacing)
            loaded = {episode.volume: (volume, spacing, labels, bounds)}
        volume, spacing, labels, bounds = loaded[episode.volume]
        params = answers(policy, episode)
        images = [ts.render_rgba(volume, p, spacing, dict(scans.DEFAULT_CAMERA), bounds, labels) for p in params]
        out.append({"text": str(episode.instruction.get("text", "")), "kind": episode.kind, "volume": episode.volume,
                    "attainment": [episode.attainment(p) for p in params[1:]], "images": images})
        print(f"[episodes] rendered {i}: {out[-1]['text']!r} {[round(a, 2) for a in out[-1]['attainment']]}",
              flush=True)
    return out


KIND_COLOURS = {"relative": ts.BLUE, "absolute": ts.PURPLE, "compound": ts.ORANGE,
                "show_only": ts.GREEN, "brightness": "#9a6700"}
HEADERS = ["Start", "Policy", "+ Planning", "+ 200 renders"]
SUBHEADERS = ["", "one forward pass", "through the model", "warm search"]


def attainment_colour(value):
    """Red below 0, amber up to 0.5, green above; the badge colour."""
    if value < 0.0:
        return ts.RED
    if value < 0.5:
        return "#bf8700"
    if value < 0.8:
        return "#4d9a2a"
    return ts.GREEN


def rounded_image(ax, image, radius=0.06, edge=None):
    """`image` in `ax` with rounded corners; optional coloured outline."""
    from matplotlib.patches import FancyBboxPatch
    shown = ax.imshow(image, extent=(0, 1, 0, 1), aspect="auto")
    box = FancyBboxPatch((0, 0), 1, 1, boxstyle=f"round,pad=0,rounding_size={radius}",
                         transform=ax.transAxes, facecolor="none", edgecolor="none")
    ax.add_patch(box)
    shown.set_clip_path(box)
    if edge is not None:
        ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle=f"round,pad=0,rounding_size={radius}",
                                    transform=ax.transAxes, facecolor="none", edgecolor=edge,
                                    linewidth=1.6, clip_on=False, zorder=5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")


def draw(rows, name):
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    box = ts.crop_box([im for r in rows for im in r["images"]], margin=14)
    h, w = box[3] - box[1], box[2] - box[0]
    width, label_w, gap = 6.3, 1.55, 0.05
    cell_w = (width - label_w - gap * len(HEADERS)) / len(HEADERS)
    cell_h = cell_w * h / w
    row_h, header_h = cell_h + 0.16, 0.56
    height = header_h + len(rows) * row_h
    fig = plt.figure(figsize=(width, height))

    def axes_at(x, y, ww, hh):        # inches from the top-left corner
        return fig.add_axes([x / width, 1 - (y + hh) / height, ww / width, hh / height])

    x_cells = [label_w + gap + c * (cell_w + gap) for c in range(len(HEADERS))]
    for c, (title, sub) in enumerate(zip(HEADERS, SUBHEADERS)):
        xc = (x_cells[c] + cell_w / 2) / width
        final = c == len(HEADERS) - 1
        fig.text(xc, 1 - 0.15 / height, title, ha="center", va="center", fontsize=8.6,
                 fontweight="bold", color=ts.BLUE if final else ts.INK)
        if sub:
            fig.text(xc, 1 - 0.31 / height, sub, ha="center", va="center", fontsize=6.6,
                     style="italic", color=ts.MUTED)
    # one timeline under the titles: start -> policy -> planning -> search
    y_line = 1 - 0.46 / height
    centres = [(x + cell_w / 2) / width for x in x_cells]
    fig.add_artist(FancyArrowPatch((centres[0], y_line), (centres[-1] + 0.5 * cell_w / width, y_line),
                                   transform=fig.transFigure, arrowstyle="-|>", mutation_scale=8,
                                   color=ts.GRID, linewidth=1.2, zorder=1))
    for c, xc in enumerate(centres):
        final = c == len(centres) - 1
        fig.add_artist(plt.Circle((xc, y_line), 0.028 / width, transform=fig.transFigure,
                                  facecolor=ts.BLUE if final else ts.MUTED, edgecolor="white",
                                  linewidth=0.8, zorder=2))

    for r, row in enumerate(rows):
        top = header_h + r * row_h
        # label card
        card = axes_at(0.0, top + 0.04, label_w - 0.06, cell_h)
        card.axis("off")
        card.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.06",
                                      transform=card.transAxes, facecolor=ts.PANEL, edgecolor=ts.GRID,
                                      linewidth=0.6))
        colour = KIND_COLOURS.get(row["kind"], ts.INK)
        card.text(0.08, 0.86, KIND_NAMES.get(row["kind"], row["kind"]).upper(), transform=card.transAxes,
                  ha="left", va="center", fontsize=5.8, fontweight="bold", color="white",
                  bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.6", facecolor=colour, edgecolor="none"))
        quoted = "\n".join(textwrap.wrap(f"\u201c{row['text']}\u201d", width=20))
        card.text(0.08, 0.52, quoted, transform=card.transAxes, ha="left", va="center", fontsize=8.0,
                  style="italic", color=ts.INK, linespacing=1.25)
        card.text(0.08, 0.12, row["volume"], transform=card.transAxes, ha="left",
                  va="center", fontsize=6.2, color=ts.MUTED, family="monospace")
        for c, image in enumerate(row["images"]):
            final = c == len(HEADERS) - 1
            ax = axes_at(x_cells[c], top + 0.04, cell_w, cell_h)
            rounded_image(ax, ts.on_black(ts.crop(image, box)), edge=ts.BLUE if final else None)
            if c == 0:
                continue
            value = round(float(row["attainment"][c - 1]), 2) + 0.0   # no "-0.00"
            ax.text(0.95, 0.05, f"{value:.2f}", transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=7.4 if final else 6.8, fontweight="bold", color="white", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.3,rounding_size=0.5",
                              facecolor=attainment_colour(value), edgecolor="none", alpha=0.95))
    ts.save(fig, name, dpi=300)


ROWS_CACHE = "out/thesis/episodes_rows_{}.pkl"


def cached_rows(policy, episodes, indices, name):
    import pickle
    path = ROWS_CACHE.format(name)
    if os.path.exists(path) and os.environ.get("RERENDER") != "1":
        return pickle.load(open(path, "rb"))
    rows = render_rows(policy, episodes, indices)
    pickle.dump(rows, open(path, "wb"))
    return rows


def main():
    visibility.use_device("auto")
    policy_metadata(CHECKPOINT)
    policy = model_based.ModelBasedPolicy.load(CHECKPOINT)
    episodes = fixed_episodes(SPLIT, EPISODES)
    rows = scores(policy, episodes)
    random, failures = pick(rows)
    print(f"[episodes] random {random}, failures {failures}")
    draw(cached_rows(policy, episodes, random, "random"), "episodes_random.png")
    draw(cached_rows(policy, episodes, failures, "failures"), "episodes_failures.png")


if __name__ == "__main__":
    main()
