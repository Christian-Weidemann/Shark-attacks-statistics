"""One look for every figure. Widths are inches; 6.3 is the text width of an A4 report."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "results" / "figures"
TABLES = ROOT / "results" / "tables"

BLUE, ORANGE, TEAL, PURPLE, GREY, LIGHT = "#1f5fa8", "#c8551b", "#1b8a7a", "#7a4fa3", "#6b6b6b", "#c9c9c9"
WIDTH = 6.3


def set_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "axes.grid": False, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
        "figure.constrained_layout.use": True, "savefig.dpi": 300, "savefig.bbox": "tight",
    })


def place_labels(fig, ax, texts, points, dodge=6):
    """Label points without overlap. Call it last, once the layout is final.

    texts: (x, y, label, colour). points: every (x, y) that a label should not cover.
    Each label tries 8 directions at 4 distances and keeps the least crowded place.
    """
    fig.canvas.draw()
    fig.set_layout_engine("none")
    renderer, px = fig.canvas.get_renderer(), fig.dpi / 72
    taken = [(x - dodge * px, y - dodge * px, x + dodge * px, y + dodge * px) for x, y in ax.transData.transform(points)]
    frame = ax.get_window_extent()
    sides = [(1, 0, "left", "center"), (-1, 0, "right", "center"), (0, 1, "center", "bottom"), (0, -1, "center", "top"),
             (.7, .7, "left", "bottom"), (-.7, .7, "right", "bottom"), (.7, -.7, "left", "top"), (-.7, -.7, "right", "top")]
    for x, y, label, colour in texts:
        best = None
        for dist in (6, 13, 21, 30):
            for dx, dy, ha, va in sides:
                line = {"arrowstyle": "-", "color": GREY, "lw": 0.5, "shrinkB": 2} if dist > 6 else None
                t = ax.annotate(label, (x, y), xytext=(dx * dist, dy * dist), textcoords="offset points",
                                ha=ha, va=va, fontsize=7, color=colour, arrowprops=line)
                t.update_positions(renderer)              # apply the offset before measuring
                b = Text.get_window_extent(t, renderer)
                overlap = sum(max(0, min(b.x1, r[2]) - max(b.x0, r[0])) * max(0, min(b.y1, r[3]) - max(b.y0, r[1])) for r in taken)
                outside = b.x0 < frame.x0 or b.x1 > frame.x1 or b.y0 < frame.y0 or b.y1 > frame.y1
                cost = overlap / px**2 + 1e4 * outside + dist
                if best is None or cost < best[0]:
                    if best:
                        best[1].remove()
                    best = (cost, t, (b.x0, b.y0, b.x1, b.y1))
                else:
                    t.remove()
        taken.append(best[2])


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)
    print(f"  figure: results/figures/{name}.png")


def save_table(df, name, index=False):
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"{name}.csv", index=index, float_format="%.4g", encoding="utf-8")
    print(f"  table:  results/tables/{name}.csv")
