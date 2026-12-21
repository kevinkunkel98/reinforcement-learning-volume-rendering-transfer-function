"""Title-page strip in the style of the T2TF teaser (Jeong et al. 2024): one
row of renders of the same CT scan, each with its transfer function in a small
framed panel below, no instruction text. Every render is what the viewer
answers to one spoken command (hybrid parser, policy + planning + the
200-evaluation refine), run from the task's start on the default scan in a
throwaway session. Light theme, renders on a transparent background
(thesis_style.render_rgba).

    .venv/bin/python docs/thesis/scripts/make_title_strip.py      # RERENDER=1 to redo the renders
"""
import os
import pickle
import tempfile

import thesis_style as ts  # noqa: F401  (sets the working directory and style first)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

import transfer
import visibility
from anatomy import CANONICAL_PEAK_ORDER
from session import Session

SCAN = "ts_s0477"
COMMANDS = [
    "hide everything but the lungs and the heart",
    "remove everything except the bones",
    "the soft tissue is in the way, fade it out",
    "I want to focus on the liver, hide everything else",
]
CACHE = os.path.join("out", "thesis", "title_tiles_v2.pkl")
HU_RANGE = (-1050.0, 1600.0)          # the part of CENTER_RANGE where the CT has tissue
UNLABELLED = "#8c959f"


def run():
    visibility.use_device("auto")
    tiles = []
    with tempfile.TemporaryDirectory() as tmp:
        sess = Session(SCAN, path=os.path.join(tmp, "session.json"))
        for text in COMMANDS:
            sess.command(text, parser="hybrid", mode="policy", defer_refine=False)
            step = sess.state()["current"]
            params = np.asarray(step["params"], dtype=float)
            image = ts.render_rgba(sess.volume, params, sess.spacing, step["camera"],
                                   sess._frame_bounds, sess.labels)
            tiles.append({"text": text, "params": params, "image": image})
            print(f"[title] {text!r} -> {step.get('understood')} ({step.get('parser_used')}, {step['mode']})")
            while sess.state()["cursor"] > 0:
                sess.back()
    return tiles


def tf_curves(params):
    """[(colour, opacity over HU)] per class, unlabelled first, as the renderer applies them."""
    hu = np.linspace(*HU_RANGE, 1200)
    rows = transfer.label_scoped_tables(params, hu, CANONICAL_PEAK_ORDER)
    curves = [(to_rgb(UNLABELLED), rows[0][0])]
    for i, name in enumerate(CANONICAL_PEAK_ORDER):
        rgb = transfer.peak_internal(params, transfer.ANATOMICAL_PEAK_INDEX[name])["rgb"]
        curves.append((tuple(np.clip(rgb, 0, 1)), rows[i + 1][0]))
    return hu, curves


def draw_tf(ax, params):
    hu, curves = tf_curves(params)
    top = max(0.05, max(float(c.max()) for _, c in curves)) * 1.15
    for colour, curve in curves:
        if curve.max() < 1e-3:
            continue
        ax.fill_between(hu, curve, color=colour, alpha=0.55, linewidth=0)
        ax.plot(hu, curve, color=np.array(colour) * 0.65, linewidth=0.6)
    ax.set_xlim(*HU_RANGE)
    ax.set_ylim(0, top)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(ts.INK)
        spine.set_linewidth(0.6)


def draw(tiles):
    box = ts.crop_box([t["image"] for t in tiles], margin=10)
    images = [ts.crop(t["image"], box) for t in tiles]
    h, w = images[0].shape[:2]
    n = len(tiles)
    width = 6.1
    cell = width / n
    render_h = cell * h / w
    tf_h = 0.42
    fig = plt.figure(figsize=(width, render_h + tf_h + 0.08))
    for k, (tile, image) in enumerate(zip(tiles, images)):
        x0 = k / n
        gap = 0.006
        ax = fig.add_axes([x0 + gap, (tf_h + 0.08) / fig.get_figheight(), 1 / n - 2 * gap,
                           render_h / fig.get_figheight()])
        ax.imshow(ts.on_black(image), aspect="auto")
        ax.axis("off")
        inset = fig.add_axes([x0 + 0.12 / n, 0.0, 0.76 / n, tf_h / fig.get_figheight()])
        draw_tf(inset, tile["params"])
    ts.save(fig, "title_renders.png", dpi=300)


if __name__ == "__main__":
    if os.path.exists(CACHE) and os.environ.get("RERENDER") != "1":
        tiles = pickle.load(open(CACHE, "rb"))
    else:
        tiles = run()
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        pickle.dump(tiles, open(CACHE, "wb"))
    draw(tiles)
