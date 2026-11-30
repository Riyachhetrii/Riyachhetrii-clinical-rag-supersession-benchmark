"""Draws Figure 1 (pipeline diagram). Usage: python scripts/make_pipeline_figure.py runs/full/figures/fig1_pipeline.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
INK, INK2, BLUE, LIGHT = "#0b0b0b", "#52514e", "#2a78d6", "#cde2fb"
fig, ax = plt.subplots(figsize=(7.4, 3.3), dpi=220)
ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")
def box(x, y, w, h, title, sub, dashed=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                       fc=LIGHT if not dashed else "white", ec=BLUE, lw=1.3,
                       ls=(0, (3, 2)) if dashed else "-")
    ax.add_patch(p)
    ax.text(x + w/2, y + h*0.66, title, ha="center", va="center", fontsize=8.2, color=INK, weight="bold")
    ax.text(x + w/2, y + h*0.28, sub, ha="center", va="center", fontsize=6.4, color=INK2)
def arrow(x1, y1, x2, y2, label=None, lx=None, ly=None):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, color=INK2, lw=1))
    if label:
        ax.text(lx if lx is not None else (x1+x2)/2, ly if ly is not None else (y1+y2)/2 + 1.6, label,
                ha="center", fontsize=5.8, color=INK2, style="italic")
W, H = 17, 9
top, bot = 32, 8
xs = [2, 27, 52, 77]
box(xs[0], top, W, H, "1. Fetch", "USPSTF current +\narchived pages", True)
box(xs[1], top, W, H, "2. Build", "88 items, 4 strata\nevent-level split")
box(xs[2], top, W, H, "3. Generate", "3 models x grid\n~3,600 calls", True)
box(xs[3], top, W, H, "4. Judge", "key-fact + 2 cross-\nfamily model judges", True)
box(xs[3], bot, W, H, "5. Human labels", "60 blind labels\nCohen's kappa")
box(xs[2], bot, W, H, "6. Analyze", "metrics, bootstrap CIs\nMcNemar + Holm")
box(xs[1], bot, W, H, "7. Figures", "report figures\nand tables")
for i in range(3):
    arrow(xs[i] + W + 0.6, top + H/2, xs[i+1] - 0.6, top + H/2,
          ["events", "prompts", "responses"][i], ly=top + H/2 - 4.2)
arrow(xs[3] + W/2, top - 0.6, xs[3] + W/2, bot + H + 0.6, "labels", lx=xs[3] + W/2 + 4, ly=(top + bot + H)/2)
arrow(xs[3] - 0.6, bot + H/2, xs[2] + W + 0.6, bot + H/2, "kappa", ly=bot + H/2 - 4.2)
arrow(xs[2] - 0.6, bot + H/2, xs[1] + W + 0.6, bot + H/2, "tables", ly=bot + H/2 - 4.2)
ax.text(xs[0], 3, "Dashed: needs internet (fetch) or a GPU with Ollama (generate, judge). Solid: runs on a laptop.",
        fontsize=6.2, color=INK2)
ax.text(xs[0] + W/2, bot + H/2, "data/events_spec.jsonl\ndata/items.jsonl\n(authored)", ha="center", va="center", fontsize=6.2, color=INK2)
arrow(xs[0] + W/2, bot + H + 0.2, xs[0] + W/2, top - 0.6)
import sys
fig.savefig(sys.argv[1] if len(sys.argv) > 1 else "fig1_pipeline.png", bbox_inches="tight", facecolor="white")
