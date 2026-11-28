"""Figure 4.3: the same six instructions answered on task v2 and v3, laid
out for a page (the contact sheet it comes from is one 1272 x 4248 column).

Source: docs/experiments/2026-10-19-renders/ts_s0477_v2_vs_v3.png, six rows
of (start | v2 policy + 200 | v3 policy + 200), each row a 28 px label strip
over a 680 px render strip of three 424 px cells. The start is the same in
every row (the v2 start), so it is shown once. Attainments are read off the row labels.

    .venv/bin/python docs/thesis/scripts/make_task_versions.py
"""
import thesis_style as ts
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

SOURCE = "docs/experiments/2026-10-19-renders/ts_s0477_v2_vs_v3.png"
ROW_TOPS = [0, 708, 1416, 2124, 2832, 3540]
LABEL_H, IMAGE_H, CELL_W = 28, 680, 424
ROWS = [  # instruction, v2 attainment, v3 attainment (from the sheet's labels)
    ("more bone", 1.00, 0.99),
    ("show only\nthe kidneys", 0.60, 0.65),
    ("less lungs", 1.00, 1.00),
    ("high opacity\nliver", 0.87, 0.98),
    ("more heart,\nless bone", 0.98, 0.98),
    ("brighten\nthe spleen", 0.94, 0.97),
]


def cells():
    sheet = np.asarray(Image.open(SOURCE).convert("RGB"))
    out = []
    for top in ROW_TOPS:
        strip = sheet[top + LABEL_H: top + LABEL_H + IMAGE_H]
        out.append([strip[:, k * CELL_W:(k + 1) * CELL_W] for k in range(3)])
    return out


def crop_box(images, threshold=18, margin=8):
    mask = np.zeros(images[0].shape[:2], bool)
    for im in images:
        mask |= im.max(axis=2) > threshold
    rows, cols = np.where(mask)
    return (max(rows.min() - margin, 0), rows.max() + margin, max(cols.min() - margin, 0), cols.max() + margin)


def main():
    grid = cells()
    starts = [row[0] for row in grid]
    assert all(np.abs(s.astype(int) - starts[0]).mean() < 2 for s in starts), "starts differ"
    top, bottom, left, right = crop_box([im for row in grid for im in row])
    cut = lambda im: im[top:bottom, left:right]  # noqa: E731

    n = len(ROWS) + 1
    aspect = (bottom - top) / (right - left)
    width = 6.1
    cell_w = width / n
    fig = plt.figure(figsize=(width, 2 * cell_w * aspect + 0.75))
    gs = fig.add_gridspec(2, n, wspace=0.04, hspace=0.22, left=0.0, right=1.0, top=0.86, bottom=0.04)
    start_ax = fig.add_subplot(gs[:, 0])
    start_ax.imshow(cut(starts[0]))
    start_ax.set_title("start (v2)", fontsize=7.6, pad=4)
    start_ax.axis("off")
    for j, (instruction, a2, a3) in enumerate(ROWS):
        for i, (version, value) in enumerate((("v2", a2), ("v3", a3))):
            ax = fig.add_subplot(gs[i, j + 1])
            ax.imshow(cut(grid[j][i + 1]))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.text(0.5, -0.02, f"{version}: {value:.2f}", transform=ax.transAxes, ha="center", va="top",
                    fontsize=7.2, color=ts.INK)
            if i == 0:
                ax.set_title(f"“{instruction}”", fontsize=7.6, pad=4)
    ts.save(fig, "v2_vs_v3_render.png", dpi=300)


if __name__ == "__main__":
    main()
