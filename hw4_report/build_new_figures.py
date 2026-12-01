"""
The three HW4 figures that did not exist in HW3, drawn in the HW3 style (same font, colours, grid).
All numbers come from Checking_results/ (Support_check.py, the verification of tone changes) and the
data card, so the script needs no data files:  python build_new_figures.py <output folder>
"""
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("figures")
OUT.mkdir(parents=True, exist_ok=True)

# HW3 style (eda_assets/eda_config.json and eda_utils.py)
BLUE, BLUE_LIGHT, PINK = "#2a78d6", "#9ec5f4", "#c2477a"
INK, INK2, MUTED, GRID, AXIS, SURFACE, CONTEXT = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb", "#cfcdc5"
fonts = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"] if f in fonts), "DejaVu Sans")
mpl.rcParams.update({
    "font.family": FONT, "font.size": 10, "text.color": INK,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "savefig.dpi": 200,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.7,
    "axes.axisbelow": True, "axes.labelcolor": INK2, "axes.labelsize": 9.5,
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "ytick.major.size": 0, "legend.frameon": False,
    "legend.fontsize": 9.2, "legend.labelcolor": INK2, "patch.linewidth": 0,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("saved", name)


# ---------------------------------------------------------------- Figure 1: from raw archive to analysis base
steps = [("All posts and comments in the 7 communities\n(2019 and 2022)", 37.82, CONTEXT),
         ("About Ukraine or Russia's aggression\n(topic filter, bots and duplicates removed)", 7.79, BLUE_LIGHT),
         ("Core records for content and tone\n(US domestic politics and lifestyle set aside)", 7.70, BLUE)]
fig, ax = plt.subplots(figsize=(8.6, 2.6))
for i, (label, v, c) in enumerate(steps):
    ax.barh(i, v, color=c, height=0.62)
    ax.text(v + 0.5, i, f"{v:.1f} million", va="center", fontsize=10, color=INK, weight="bold")
ax.set_yticks(range(3), [s[0] for s in steps], fontsize=9)
ax.invert_yaxis()
ax.set_xlim(0, 46)
ax.set_xlabel("Posts and comments (millions)")
ax.grid(axis="y", visible=False)
ax.grid(axis="x")
ax.text(45.5, 1.5, "For tone, these records yield\n10.4 million (record, country) pairs\nrated by the model", ha="right",
        va="center", fontsize=8.8, color=INK2, style="italic", linespacing=1.4)
save(fig, "fig01_data_funnel")

# ---------------------------------------------------------------- Figure 5: weapons talk, corrected for precision
periods = ["2019", "2022, before\n24 Feb", "2022, from\n24 Feb"]
support = [0.21, 1.40, 1.84]
in_use = [0.00, 0.19, 2.52]
total = [0.21, 1.59, 4.36]
lo, hi = [0.08, 1.11, 3.25], [0.46, 1.99, 5.08]
fig, ax = plt.subplots(figsize=(7.2, 3.6))
x = range(3)
ax.bar(x, support, width=0.55, color=BLUE, label="support for Ukraine (sending, promising, debating weapons)")
ax.bar(x, in_use, width=0.55, bottom=support, color=BLUE_LIGHT, label="Ukraine's weapons in action",
       edgecolor=SURFACE, linewidth=2)
ax.errorbar(x, total, yerr=[[t - l for t, l in zip(total, lo)], [h - t for t, h in zip(total, hi)]],
            fmt="none", ecolor=INK2, elinewidth=1.1, capsize=4)
for xi, t, h in zip(x, total, hi):
    ax.text(xi + 0.08, h + 0.12, f"{t:.2f}%", ha="left", va="bottom", fontsize=10, weight="bold", color=INK)
ax.set_xticks(list(x), periods)
ax.set_ylabel("Share of core records (%)")
ax.set_ylim(0, 6)
ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, p: f"{v:.0f}%"))
ax.legend(loc="upper left", fontsize=8.8)
ax.text(-0.25, 4.55, "Lower bound: keyword share × precision\nfrom a hand check of 150 records; whiskers = 95% CI",
        ha="left", va="top", fontsize=8.2, color=MUTED, style="italic")
save(fig, "fig05_weapons_talk")

# ---------------------------------------------------------------- Figure 9: change in net tone with CIs
rows = [  # entity, change, ci low, ci high (thread-clustered bootstrap, 2019 -> 2022 war)
    ("Hungary", -17.8, -21.3, -14.0), ("Russia", -6.9, -7.4, -6.4), ("Iran", -4.9, -8.2, -1.4),
    ("Belarus", -4.6, -6.4, -2.7), ("Serbia", -4.6, -8.2, -0.5), ("India", -3.8, -8.7, 1.7),
    ("France", 1.5, -1.1, 4.1), ("China", 2.7, 0.3, 5.2), ("NATO", 5.4, 3.7, 7.2), ("Latvia", 5.5, 2.7, 8.7),
    ("Norway", 5.6, 2.3, 9.1), ("Germany", 5.7, 3.7, 7.4), ("Estonia", 6.4, 3.4, 9.7), ("Lithuania", 7.1, 4.4, 9.5),
    ("Sweden", 7.8, 3.6, 11.6), ("Poland", 8.6, 6.9, 10.1), ("Finland", 9.5, 6.0, 12.6), ("UK", 13.9, 11.5, 16.4),
    ("Israel", 14.1, 8.6, 18.8), ("Canada", 14.7, 11.1, 18.4), ("Ukraine", 16.4, 16.0, 16.8),
    ("Turkey", 19.1, 16.1, 22.2), ("USA", 19.7, 18.6, 21.1)]
NEIGH = {"Finland", "Lithuania", "Estonia", "Norway", "Poland", "Latvia"}
SPOIL = {"Hungary", "Belarus", "Iran"}
fig, ax = plt.subplots(figsize=(8.2, 6.6))
for i, (e, d, l, h) in enumerate(rows):
    c = BLUE if e in NEIGH else PINK if e in SPOIL else MUTED
    ax.plot([l, h], [i, i], color=c, lw=1.6, alpha=0.75, solid_capstyle="round")
    ax.plot(d, i, "o", color=c, ms=7.5, mec=SURFACE, mew=1.2, zorder=3)
    ax.text(h + 0.6 if d >= 0 else l - 0.6, i, f"{d:+.1f}", va="center", ha="left" if d >= 0 else "right",
            fontsize=8.4, color=INK2)
ax.set_yticks(range(len(rows)), [r[0] for r in rows])
for lab in ax.get_yticklabels():
    if lab.get_text() in NEIGH | SPOIL:
        lab.set_fontweight("bold")
        lab.set_color(INK)
ax.axvline(0, color=INK2, lw=0.9)
ax.set_xlim(-25, 26)
ax.grid(axis="y", visible=False)
ax.grid(axis="x")
ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, p: "0" if v == 0 else f"{v:+.0f}"))
ax.set_xlabel("Change in net tone, 2019 → 2022 from 24 February (percentage points)")
handles = [mpl.lines.Line2D([], [], color=c, marker="o", lw=1.6, ms=7) for c in (BLUE, PINK, MUTED)]
ax.legend(handles, ["Russia's neighbours that backed Ukraine", "Spoilers: Hungary, Belarus, Iran",
                    "other countries and organisations"], loc="lower right", fontsize=8.8)
save(fig, "fig09_tone_change")
