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


def draw(rows, name):
    box = ts.crop_box([im for r in rows for im in r["images"]])
    h, w = box[3] - box[1], box[2] - box[0]
    label_w = 1.35
    cell_w = (6.1 - label_w) / len(COLUMNS)
    cell_h = cell_w * h / w
    fig = plt.figure(figsize=(6.1, len(rows) * (cell_h + 0.22) + 0.45))
    gs = fig.add_gridspec(len(rows), len(COLUMNS) + 1, width_ratios=[label_w / cell_w] + [1] * len(COLUMNS),
                          wspace=0.04, hspace=0.18, left=0.0, right=1.0, top=1 - 0.4 / fig.get_figheight(),
                          bottom=0.02)
    for r, row in enumerate(rows):
        text_ax = fig.add_subplot(gs[r, 0])
        text_ax.axis("off")
        quoted = "\n".join(textwrap.wrap(f"“{row['text']}”", width=22))
        text_ax.text(0.0, 0.54, quoted, ha="left", va="bottom", fontsize=7.6, transform=text_ax.transAxes,
                     linespacing=1.2)
        text_ax.text(0.0, 0.48, f"{KIND_NAMES.get(row['kind'], row['kind'])} · {row['volume']}",
                     ha="left", va="top", fontsize=6.6, color=ts.MUTED, transform=text_ax.transAxes)
        for c, image in enumerate(row["images"]):
            ax = fig.add_subplot(gs[r, c + 1])
            ax.imshow(ts.crop(image, box))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if r == 0:
                ax.set_title(COLUMNS[c], fontsize=7.6, pad=4)
            if c > 0:
                value = round(float(row["attainment"][c - 1]), 2) + 0.0   # no "-0.00"
                ax.text(0.5, -0.03, f"{value:.2f}", transform=ax.transAxes, ha="center", va="top",
                        fontsize=7.4, color=ts.BLUE if c == 3 else ts.INK)
    ts.save(fig, name, dpi=300)


def main():
    visibility.use_device("auto")
    policy_metadata(CHECKPOINT)
    policy = model_based.ModelBasedPolicy.load(CHECKPOINT)
    episodes = fixed_episodes(SPLIT, EPISODES)
    rows = scores(policy, episodes)
    random, failures = pick(rows)
    print(f"[episodes] random {random}, failures {failures}")
    draw(render_rows(policy, episodes, random), "episodes_random.png")
    draw(render_rows(policy, episodes, failures), "episodes_failures.png")


if __name__ == "__main__":
    main()
