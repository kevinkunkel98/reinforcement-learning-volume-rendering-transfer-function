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
import textwrap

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
    """The transfer function as glowing curves on black, a thin baseline below."""
    hu, curves = tf_curves(params)
    top = max(0.05, max(float(c.max()) for _, c in curves)) * 1.12
    for colour, curve in curves:
        if curve.max() < 1e-3:
            continue
        ax.fill_between(hu, curve, color=colour, alpha=0.45, linewidth=0)
        ax.plot(hu, curve, color=np.clip(np.array(colour) * 1.1, 0, 1), linewidth=0.7)
    ax.axhline(0, color="#6e7781", linewidth=0.6)
    ax.set_xlim(*HU_RANGE)
    ax.set_ylim(0, top)
    ax.set_facecolor("black")
    ax.axis("off")


def draw(tiles):
    """A black band as wide as the cover text: renders, their transfer functions and
    the spoken command in quotes below each."""
    box = ts.crop_box([t["image"] for t in tiles], margin=4)
    images = [ts.crop(t["image"], box) for t in tiles]
    h, w = images[0].shape[:2]
    n = len(tiles)
    page_w, side, gap = 6.30, 0.22, 0.14          # inches (the cover text width, 16 cm)
    cell = (page_w - 2 * side - (n - 1) * gap) / n
    render_h = cell * h / w
    top_pad, tf_h, tf_gap, text_h, bottom_pad = 0.28, 0.30, 0.10, 0.40, 0.22
    fig_h = top_pad + render_h + tf_gap + tf_h + text_h + bottom_pad
    fig = plt.figure(figsize=(page_w, fig_h), facecolor="black")

    def box_at(x, y, bw, bh):                     # inches from bottom-left to figure fraction
        return [x / page_w, y / fig_h, bw / page_w, bh / fig_h]

    for k, (tile, image) in enumerate(zip(tiles, images)):
        x = side + k * (cell + gap)
        y_render = fig_h - top_pad - render_h
        ax = fig.add_axes(box_at(x, y_render, cell, render_h))
        ax.imshow(ts.on_black(image), aspect="auto")
        ax.axis("off")
        y_tf = y_render - tf_gap - tf_h
        inset = fig.add_axes(box_at(x + 0.08 * cell, y_tf, 0.84 * cell, tf_h))
        draw_tf(inset, tile["params"])
        quote = "\u201c" + "\n".join(textwrap.wrap(tile["text"], 29)) + "\u201d"
        fig.text((x + cell / 2) / page_w, (y_tf - 0.07) / fig_h, quote, ha="center", va="top",
                 color="#d0d7de", fontsize=7.6, style="italic", linespacing=1.25)
    fig.savefig(os.path.join(ts.FIG_DIR, "title_renders.png"), dpi=300, facecolor="black")
    plt.close(fig)
    print("[figure] wrote figures/title_renders.png")


if __name__ == "__main__":
    if os.path.exists(CACHE) and os.environ.get("RERENDER") != "1":
        tiles = pickle.load(open(CACHE, "rb"))
    else:
        tiles = run()
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        pickle.dump(tiles, open(CACHE, "wb"))
    draw(tiles)
