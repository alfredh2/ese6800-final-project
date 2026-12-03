"""Schematic of what an induction head does on a repeated bigram.

Draws the example sentence "... such as Albert Camus. The best known work of
Albert" and overlays the three steps of the induction mechanism:

  1. the current token is identified as a bigram prefix seen earlier,
  2. the head attends to the token that followed that earlier occurrence,
  3. the attended token is copied into the next-token distribution.

Colour A marks the prefix (the two "Albert"s and step 1), colour B marks the
copied token (the two "Camus"es and step 3); step 2 is a gradient A -> B
because it is the hand-off from the prefix to the token being copied.

Outputs PNG / PDF / SVG into docs/final/ (or the directory given as the first argument).
"""

from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, FancyBboxPatch, Polygon
from matplotlib.textpath import TextPath

# ----------------------------------------------------------------- geometry --
W, H = 1060.0, 380.0          # initial canvas in points (cropped at the end)
FS = 17.0                     # token font size
LFS = 11.5                    # label font size
PAD = 9.0                     # horizontal padding inside a token box
GAP = 5.0                     # gap between token boxes
GHOST_GAP = 16.0              # extra gap before the predicted token
X0 = 26.0                     # left margin
BASE = 198.0                  # text baseline of the token row
BOX_TOP = BASE + 19.0
BOX_BOT = BASE - 9.0

# ------------------------------------------------------------------- colors --
A, A_FILL = "#2A62B0", "#DDE8F6"                       # prefix ("Albert", step 1)
B, B_FILL, B_GHOST = "#23894F", "#DAF0E2", "#F1F9F4"   # copied ("Camus", step 3)
INK, MUTED, DARK = "#1b1b1b", "#8a8a8a", "#3a3a3a"
EDGE = "#c9c9c9"
AB_CMAP = LinearSegmentedColormap.from_list("ab", [A, B])

TOK_FP = FontProperties(family="DejaVu Sans", size=FS)
LAB_FP = FontProperties(family="DejaVu Sans", size=LFS)


def ink_width(s: str, fp: FontProperties, size: float) -> float:
    if not s.strip():
        return 0.0
    return TextPath((0, 0), s, size=size, prop=fp).get_extents().width


# tokens: (text, role)
TOKENS = [
    ("such", None),
    ("as", None),
    ("Albert", "match"),
    ("Camus", "copy"),
    (".", None),
    ("The", None),
    ("best", None),
    ("known", None),
    ("work", None),
    ("of", None),
    ("Albert", "current"),
]

fig = plt.figure(figsize=(W / 72.0, H / 72.0))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

# ---------------------------------------------------------------- token row --
ax.text(X0, BASE, "…", fontproperties=TOK_FP, color=MUTED,
        ha="left", va="baseline")

x = X0 + ink_width("…", TOK_FP, FS) + 10.0
centers: dict[str, float] = {}

for text, role in TOKENS:
    w = max(ink_width(text, TOK_FP, FS), 6.0) + 2 * PAD
    if role == "match":
        face, ec, lw, tc = A_FILL, A, 1.2, A
    elif role == "copy":
        face, ec, lw, tc = B_FILL, B, 1.2, B
    elif role == "current":
        face, ec, lw, tc = A_FILL, "#2b2b2b", 2.2, INK
    else:
        face, ec, lw, tc = "#ffffff", EDGE, 1.0, INK

    ax.add_patch(
        FancyBboxPatch(
            (x, BOX_BOT), w, BOX_TOP - BOX_BOT,
            boxstyle="round,pad=0,rounding_size=4",
            linewidth=lw, edgecolor=ec, facecolor=face, zorder=2,
        )
    )
    weight = "bold" if role else "normal"
    ax.text(x + w / 2, BASE, text, fontproperties=TOK_FP, color=tc,
            ha="center", va="baseline", zorder=3, fontweight=weight)
    if role:
        centers[role] = x + w / 2
    x += w + GAP

# ------------------------------------------------- ghosted predicted token --
x += GHOST_GAP
gw = ink_width("Camus", TOK_FP, FS) + 2 * PAD
ax.add_patch(
    FancyBboxPatch(
        (x, BOX_BOT), gw, BOX_TOP - BOX_BOT,
        boxstyle="round,pad=0,rounding_size=4",
        linewidth=1.4, edgecolor=B, facecolor=B_GHOST,
        linestyle=(0, (3, 2.5)), zorder=2,
    )
)
ax.text(x + gw / 2, BASE, "Camus", fontproperties=TOK_FP, color=B,
        ha="center", va="baseline", alpha=0.5, zorder=3, fontweight="bold")
centers["ghost"] = x + gw / 2
x_right = x + gw

# -------------------------------------------------------------- annotations --
ax.text(centers["current"], BOX_BOT - 7, "current token",
        color=MUTED, ha="center", va="top", fontsize=9.5)
ax.text(centers["ghost"], BOX_TOP + 6, "next-token prediction",
        color=MUTED, ha="center", va="bottom", fontsize=9.5)


def arrow(p0, p1, rad, color, lw=2.2, shrink_a=2.0, shrink_b=3.0,
          head_len=10.0, head_w=8.5, n=160):
    """Curved arrow with the same geometry as matplotlib's arc3 connection.

    `color` is a colour or a Colormap (gradient from p0 to p1).
    Returns the apex height of the arc.
    """
    (x1, y1), (x2, y2) = p0, p1
    dx, dy = x2 - x1, y2 - y1
    ctrl = np.array([(x1 + x2) / 2 + rad * dy, (y1 + y2) / 2 - rad * dx])
    P0, P2 = np.array(p0, float), np.array(p1, float)

    t = np.linspace(0, 1, 3000)[:, None]
    pts = (1 - t) ** 2 * P0 + 2 * t * (1 - t) * ctrl + t ** 2 * P2
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    total = s[-1]

    # trim both ends; the stroke stops inside the arrowhead
    tip_s = total - shrink_b
    keep = (s >= shrink_a) & (s <= tip_s - head_len * 0.7)
    idx = np.linspace(0, keep.sum() - 1, n).astype(int)
    stroke, s_stroke = pts[keep][idx], s[keep][idx]

    tip = pts[np.searchsorted(s, tip_s)]
    hb = pts[np.searchsorted(s, tip_s - head_len)]
    d = (tip - hb) / np.linalg.norm(tip - hb)
    nrm = np.array([-d[1], d[0]])
    head = [tip, hb + nrm * head_w / 2, hb - nrm * head_w / 2]

    if isinstance(color, LinearSegmentedColormap):
        segs = np.stack([stroke[:-1], stroke[1:]], axis=1)
        frac = (s_stroke[:-1] + s_stroke[1:]) / 2 / total
        ax.add_collection(LineCollection(segs, colors=color(frac),
                                         linewidths=lw, capstyle="round",
                                         joinstyle="round", zorder=4))
        head_color = color(1.0)
    else:
        ax.plot(stroke[:, 0], stroke[:, 1], color=color, lw=lw,
                solid_capstyle="round", zorder=4)
        head_color = color
    ax.add_patch(Polygon(head, closed=True, facecolor=head_color,
                         edgecolor=head_color, linewidth=0.8,
                         joinstyle="miter", zorder=4))
    return abs(rad) * abs(dx) / 2


def badge(cx, cy, n, color, r=8.0):
    if isinstance(color, LinearSegmentedColormap):
        grad = np.linspace(0, 1, 256)[None, :]
        im = ax.imshow(grad, cmap=color,
                       extent=(cx - r, cx + r, cy - r, cy + r),
                       aspect="auto", zorder=5, interpolation="bilinear")
        im.set_clip_path(Circle((cx, cy), r, transform=ax.transData))
    else:
        ax.add_patch(Circle((cx, cy), r, facecolor=color, edgecolor="none",
                            zorder=5))
    ax.text(cx, cy, str(n), color="white", ha="center", va="center",
            fontsize=9.5, fontweight="bold", zorder=6)


def label(cx, top_y, lines, color, n):
    """Numbered caption block, centred on cx, growing downward from top_y."""
    text_color = DARK if isinstance(color, LinearSegmentedColormap) else color
    wmax = max(ink_width(s, LAB_FP, LFS) for s in lines)
    y = top_y
    for s in lines:
        ax.text(cx, y, s, fontproperties=LAB_FP, color=text_color,
                ha="center", va="top", zorder=5)
        y -= LFS * 1.3
    badge(cx - wmax / 2 - 15.0, top_y - LFS * 0.45, n, color)
    return y  # bottom of the block


# Arc direction: positive rad bends to the right of travel. Going
# right->left that is upward; going left->right it is downward.

# 1. prefix identification: current token looks back at its earlier occurrence
y1 = BOX_TOP + 2
peak1 = arrow((centers["current"], y1), (centers["match"], y1),
              rad=0.26, color=A, lw=2.4)
top_label_y = y1 + peak1 + 24
label((centers["current"] + centers["match"]) / 2, top_label_y,
      ["identify as a bigram prefix"], A, 1)

# 2. shift by one: attend to the token that followed the match (A -> B)
y2 = BOX_BOT - 2
arrow((centers["match"] + 4, y2), (centers["copy"] - 8, y2),
      rad=0.6, color=AB_CMAP, lw=2.4)
label(centers["match"] - 10, BOX_BOT - 30,
      ["attend to following token", "(prefix matching)"], AB_CMAP, 2)

# 3. copying: raise the logit of the attended token at the current position
peak3 = arrow((centers["copy"] + 8, y2), (centers["ghost"], y2),
              rad=0.30, color=B, lw=2.4)
bottom = label((centers["copy"] + centers["ghost"]) / 2 + 20, y2 - peak3 - 10,
               ["increase probability of attended token (copying)"], B, 3)

# ------------------------------------------------------- crop to the content --
x_lo, x_hi = 0.0, x_right + X0 + 10.0
y_lo, y_hi = bottom - 4.0, top_label_y + 12.0
ax.set_xlim(x_lo, x_hi)
ax.set_ylim(y_lo, y_hi)
fig.set_size_inches((x_hi - x_lo) / 72.0, (y_hi - y_lo) / 72.0)

# ------------------------------------------------------------------ outputs --
out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                              "docs", "final")
os.makedirs(out_dir, exist_ok=True)
stem = os.path.join(out_dir, "induction_head_diagram")
fig.savefig(stem + ".png", dpi=300, facecolor="white")
fig.savefig(stem + ".pdf", facecolor="white")
fig.savefig(stem + ".svg", facecolor="white")
print("wrote", stem + ".{png,pdf,svg}",
      f"size {x_hi - x_lo:.0f}x{y_hi - y_lo:.0f} pt")
