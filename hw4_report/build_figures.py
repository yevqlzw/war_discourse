"""
Step 2 of the HW4 figures: draw every figure of the report from small tables.
    python hw4_report/build_figures.py        -> hw4_report/figures/*.png
Inputs: hw4_report/figure_data/*.csv (made by figure_data.py), Checking_results/Data/*.csv and the
hand-labelled gold sample of the tone model. No large data files are needed.

Palette (checked for colour-blind readers): yellow = attention and volume, green = positive tone and
Ukraine, pink = negative tone and Russia, grey = 2019 and context.
"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager, patheffects
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MPath

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA, OUT = HERE / "figure_data", HERE / "figures"
CHK = ROOT / "Checking_results" / "Data"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------- palette and style
# Each colour has one meaning in the whole report (checked for colour-blind readers):
#   yellow = attention and volume (everything that is not tone)
#   green  = positive tone: Ukraine, countries that warmed or are discussed warmly
#   pink   = negative tone: Russia, countries that cooled
#   grey   = 2019 and context
ATTN, ATTN_LIGHT, ATTN_TEXT = "#e0a100", "#f6dd94", "#9a6a00"
POS, POS_LIGHT = "#1d7a4f", "#bfe3cf"
NEG, NEG_LIGHT = "#d6457f", "#f3c2d5"
Y2019 = "#8f8c85"
GREY, GREY_LIGHT, GREY_FAINT = "#b4b1aa", "#d9d6cf", "#eceae5"
INK, INK2, MUTED = "#232220", "#57554f", "#8a877f"
SURFACE = "#ffffff"
SEQ_ATTN = LinearSegmentedColormap.from_list("attention", ["#fdf8ea", "#f8e6b0", "#f0c860", "#e0a100", "#a86f00", "#5f3d00"])
# map of tone: pink = negative, green = positive; light green starts early so mild positive values are visible
DIVERGING = LinearSegmentedColormap.from_list("tone", [
    (0.00, "#7a1240"), (0.17, "#b8235e"), (0.33, "#e27aa3"), (0.42, "#f3c2d5"), (0.50, "#f3f1ed"),
    (0.55, "#d3eedf"), (0.62, "#a6dcbd"), (0.75, "#63ba8a"), (1.00, "#1d7a4f")])
MINUS = "−"

fonts = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"] if f in fonts), "DejaVu Sans")
mpl.rcParams.update({
    "font.family": FONT, "font.size": 9.5, "text.color": INK, "axes.labelcolor": INK2, "axes.labelsize": 9.2,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "savefig.dpi": 220,
    "axes.edgecolor": GREY, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GREY_FAINT,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "xtick.color": GREY, "ytick.color": GREY,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "xtick.labelsize": 8.8, "ytick.labelsize": 8.8,
    "ytick.major.size": 0, "xtick.major.size": 3, "legend.frameon": False, "legend.fontsize": 8.8,
    "legend.labelcolor": INK2, "patch.linewidth": 0, "lines.solid_capstyle": "round", "axes.titlesize": 9.8,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": INK, "axes.titlepad": 8,
})
HALO = [patheffects.withStroke(linewidth=3, foreground=SURFACE)]


def signed(v, d=0):
    s = f"{abs(v):.{d}f}"
    return "0" if float(s) == 0 else (f"+{s}" if v > 0 else f"{MINUS}{s}")


def fmt_signed(d=0):
    return mpl.ticker.FuncFormatter(lambda v, p: signed(v, d))


def fmt_minus(d=0):
    return mpl.ticker.FuncFormatter(lambda v, p: f"{v:.{d}f}".replace("-", MINUS))


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("saved", name)


def read(name):
    return pd.read_csv(DATA / f"{name}.csv")


def label(ax, x, y, text, color=INK2, **kw):
    kw.setdefault("fontsize", 8.6)
    return ax.text(x, y, text, color=color, path_effects=HALO, **kw)


# ---------------------------------------------------------------- Figure 1: the data pipeline
def fig_funnel():
    steps = [("All posts and comments\nin the seven communities", 37.82, GREY_LIGHT),
             ("About Ukraine or Russia's aggression\n(topic filter; bots and duplicates removed)", 7.79, ATTN_LIGHT),
             ("Core records for content and tone\n(US domestic politics and lifestyle set aside)", 7.70, ATTN)]
    fig, ax = plt.subplots(figsize=(7.4, 2.3))
    for i, (lab, v, c) in enumerate(steps):
        ax.barh(i, v, color=c, height=0.58)
        ax.text(v + 0.6, i, f"{v:.1f} million", va="center", fontsize=9.6, color=INK, weight="bold")
    ax.set_yticks(range(3), [s[0] for s in steps], fontsize=8.6, color=INK2)
    ax.invert_yaxis()
    ax.set_xlim(0, 46)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x")
    ax.set_xlabel("Posts and comments, 2019 and 2022 (millions)")
    ax.text(45.5, 1.55, "Tone: these records yield 10.4 million\n(record, country) pairs rated by the model",
            ha="right", va="center", fontsize=8.3, color=MUTED, style="italic", linespacing=1.35)
    save(fig, "fig01_data_funnel")


# ---------------------------------------------------------------- Figure 2: 2019 through US politics
def fig_2019():
    w = read("weekly_2019")
    w["week"] = pd.to_datetime(w["week"])
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    ax.bar(w["week"], w["other"], width=5.6, color=GREY_LIGHT, label="other records about Ukraine and Russia")
    ax.bar(w["week"], w["us_domestic"], width=5.6, bottom=w["other"], color=ATTN, label="US domestic politics")
    top = (w["other"] + w["us_domestic"]).max()
    for date, text, dy in [("2019-04-21", "Zelensky wins\nthe election", 0.62), ("2019-07-25", "Trump–Zelensky\nphone call", 0.62),
                           ("2019-09-24", "Impeachment\ninquiry opens", 1.0), ("2019-12-18", "House impeaches\nTrump", 0.93)]:
        d = pd.Timestamp(date)
        ax.axvline(d, color=MUTED, lw=0.8, ls=(0, (2, 2)), zorder=0)
        label(ax, d + pd.Timedelta(days=3), top * dy, text, va="top", ha="left", fontsize=8.1, linespacing=1.2)
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, p: f"{v / 1000:.0f}k" if v else "0"))
    ax.set_ylabel("Records per week")
    ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%b"))
    ax.set_xlim(pd.Timestamp("2018-12-28"), pd.Timestamp("2020-01-03"))
    ax.set_ylim(0, top * 1.06)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.13), ncol=2, handlelength=1.2)
    save(fig, "fig02_2019_us_politics")


# ---------------------------------------------------------------- Figure 3: daily attention in 2022
def fig_daily():
    d = read("daily_2022")
    d["date"] = pd.to_datetime(d["date"])
    s = d.set_index("date")["records"].asfreq("D", fill_value=0)
    roll = s.rolling(7, center=True).mean()
    fig, ax = plt.subplots(figsize=(7.4, 3.5))
    ax.fill_between(s.index, s.to_numpy(), 1, color=ATTN_LIGHT, lw=0, step="mid", alpha=0.35)
    ax.plot(roll.index, roll, color=ATTN, lw=2)
    ax.axhline(420, color=Y2019, lw=1.3, ls=(0, (4, 3)))
    label(ax, pd.Timestamp("2022-12-30"), 420 * 1.18, "2019 average: 420 a day", ha="right", va="bottom", color=MUTED)
    ax.set_yscale("log")
    ax.set_ylim(250, 400_000)
    ticks = [300, 1000, 3000, 10_000, 30_000, 100_000, 300_000]
    ax.set_yticks(ticks, ["300", "1k", "3k", "10k", "30k", "100k", "300k"])
    ax.minorticks_off()
    ax.set_ylabel("Records per day (log scale)")
    peak = s.idxmax()
    ax.annotate(f"27 Feb: {s.max():,} records,\n367 times the 2019 average", xy=(peak, s.max()),
                xytext=(peak + pd.Timedelta(days=22), 200_000), fontsize=8.4, color=INK, va="center",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8), path_effects=HALO)
    half = pd.Timestamp("2022-03-10")
    ax.annotate("half of the peak\nby 10 March", xy=(half, roll[half]), xytext=(half + pd.Timedelta(days=24), 95_000),
                fontsize=8.2, color=INK2, va="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8),
                path_effects=HALO)
    for date, text, y, ha in [("2022-04-03", "Bucha", 2600, "center"),
                              ("2022-09-06", "Kharkiv\ncounteroffensive", 2600, "right"),
                              ("2022-09-21", "mobilisation", 1500, "left"),
                              ("2022-11-11", "Kherson\nliberated", 2600, "center")]:
        dd = pd.Timestamp(date)
        ax.plot([dd, dd], [y * 1.2, roll[dd] * 0.85], color=MUTED, lw=0.7)
        shift = pd.Timedelta(days={"right": 3, "left": -3, "center": 0}[ha])
        label(ax, dd + shift, y, text, ha=ha, va="top", fontsize=7.9, linespacing=1.15)
    label(ax, pd.Timestamp("2022-12-30"), 5600, "December:\n10,200 a day", ha="right", va="top", fontsize=8.2)
    ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%b"))
    ax.set_xlim(pd.Timestamp("2022-01-01"), pd.Timestamp("2022-12-31"))
    save(fig, "fig03_daily_2022")


# ---------------------------------------------------------------- Figure 4: share of community activity
def fig_share():
    g = read("share_of_activity")
    y19 = g[g["year"] == 2019].groupby("sub")[["records", "total"]].sum()
    y22 = g[(g["year"] == 2022) & (g["mon"] >= 3)].groupby("sub")[["records", "total"]].sum()
    t = pd.DataFrame({"2019": y19["records"] / y19["total"] * 100, "2022": y22["records"] / y22["total"] * 100})
    names = {"worldnews": "r/worldnews", "europe": "r/europe", "geopolitics": "r/geopolitics",
             "credibledefense": "r/CredibleDefense", "nato": "r/NATO", "ukraine": "r/ukraine",
             "ukrainianconflict": "r/UkrainianConflict"}
    general = ["worldnews", "europe", "geopolitics", "credibledefense", "nato"]
    order = sorted(general, key=lambda k: t.loc[k, "2022"]) + ["ukraine", "ukrainianconflict"]
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    for i, k in enumerate(order):
        a, b = t.loc[k, "2019"], t.loc[k, "2022"]
        dedicated = k in ("ukraine", "ukrainianconflict")
        c = Y2019 if dedicated else ATTN
        ax.plot([a, b], [i, i], color=GREY_LIGHT if dedicated else ATTN_LIGHT, lw=3.2, zorder=1)
        ax.scatter([a], [i], s=46, color=Y2019, zorder=3, edgecolor=SURFACE, lw=1.2)
        ax.scatter([b], [i], s=58, color=c, zorder=4, edgecolor=SURFACE, lw=1.2)
        ax.text(b + (2 if b > a else -2), i, f"{b:.1f}%" if b < 10 else f"{b:.0f}%", va="center",
                ha="left" if b > a else "right", fontsize=8.4, color=INK, weight="bold" if not dedicated else "normal")
        ax.text(a - 1.4 if b > a else a + 1.4, i, f"{a:.1f}%" if a < 10 else f"{a:.0f}%", va="center",
                ha="right" if b > a else "left", fontsize=8.2, color=MUTED)
    ax.set_yticks(range(len(order)), [names[k] for k in order])
    ax.axhline(4.5, color=GREY_FAINT, lw=1)
    ax.text(83, 4.62, "communities dedicated to Ukraine", fontsize=7.9, color=MUTED, ha="right", va="bottom", style="italic")
    ax.set_xlim(-4, 84)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x")
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, p: f"{v:.0f}%"))
    ax.set_xlabel("Share of all posts and comments in the community that is about Ukraine")
    h = [mpl.lines.Line2D([], [], marker="o", ls="", color=c, ms=7) for c in (Y2019, ATTN)]
    ax.legend(h, ["2019", "March–December 2022"], loc="lower right", ncol=2)
    save(fig, "fig04_share_of_activity")


# ---------------------------------------------------------------- Figure 5: weapons talk, corrected
def fig_weapons_share():
    r = pd.read_csv(CHK / "support_results.csv")
    cs = r[r["measure"] == "corrected share"].set_index(["version", "period"])
    per = ["2019", "2022_pre", "2022_war"]
    support = [cs.loc[("strict (S)", p), "share"] * 100 for p in per]
    total = [cs.loc[("broad (S or W)", p), "share"] * 100 for p in per]
    lo = [cs.loc[("broad (S or W)", p), "lo"] * 100 for p in per]
    hi = [cs.loc[("broad (S or W)", p), "hi"] * 100 for p in per]
    in_use = [t - s for t, s in zip(total, support)]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    x = np.arange(3)
    ax.bar(x, support, width=0.52, color=ATTN, label="support for Ukraine (sending, promising, debating weapons)")
    ax.bar(x, in_use, width=0.52, bottom=support, color=ATTN_LIGHT, edgecolor=SURFACE, lw=2,
           label="Ukraine's weapons in action")
    ax.errorbar(x, total, yerr=[np.subtract(total, lo), np.subtract(hi, total)], fmt="none", ecolor=INK2,
                elinewidth=1, capsize=3.5)
    for xi, t, h in zip(x, total, hi):
        ax.text(xi + 0.09, h + 0.1, f"{t:.2f}%", ha="left", va="bottom", fontsize=9.4, weight="bold", color=INK)
    ax.set_xticks(x, ["2019", "2022, before\n24 February", "2022, from\n24 February"])
    ax.set_ylabel("Share of core records")
    ax.set_ylim(0, 6.2)
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, p: f"{v:.0f}%"))
    ax.legend(loc="upper left", handlelength=1.2)
    ax.text(-0.27, 4.75, "Keyword share × precision from a hand check of 150 records;\nlower bound; whiskers = 95% CI",
            fontsize=7.9, color=MUTED, style="italic", va="top")
    save(fig, "fig05_weapons_talk")


# ---------------------------------------------------------------- Figure 6: weapons timeline
def fig_weapons_timeline():
    w = read("weapons_weekly")
    w["week"] = pd.to_datetime(w["week"])
    w = w[(w["week"] >= "2022-01-03") & (w["week"] <= "2022-12-26")].set_index("week")
    labels = {"stinger": "Stinger", "nlaw": "NLAW", "javelin": "Javelin", "howitzers": "Howitzers",
              "bayraktar": "Bayraktar TB2", "himars": "HIMARS", "jets": "Fighter jets", "tanks": "Western tanks",
              "shahed": "Shahed drones", "patriot": "Patriot"}
    rate = w[list(labels)].div(w["core_records"], axis=0).mul(1000).rolling(3, center=True, min_periods=1).mean()
    order = rate.idxmax().sort_values().index
    scaled = (rate / rate.max())[order].T
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    ax.imshow(scaled.to_numpy(), aspect="auto", cmap=SEQ_ATTN, vmin=0, vmax=1, interpolation="nearest",
              extent=[0, len(rate), len(order), 0])
    ax.set_yticks(np.arange(len(order)) + 0.5, [labels[k] for k in order], fontsize=8.8)
    months = pd.date_range("2022-01-01", "2022-12-01", freq="MS")
    pos = [np.searchsorted(rate.index, m) for m in months]
    ax.set_xticks(pos, [m.strftime("%b") for m in months])
    ax.grid(False)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="y", length=0)
    for i, k in enumerate(order):
        pk = rate[k].idxmax()
        ax.text(len(rate) + 0.6, i + 0.5, f"{pk.day} {pk:%b}", va="center", fontsize=8, color=INK2)
    ax.text(len(rate) + 0.6, -0.35, "peak", fontsize=7.8, color=MUTED, va="bottom")
    save(fig, "fig06_weapons_timeline")


# ---------------------------------------------------------------- Figure 7: tone towards Ukraine and Russia
def fig_tone_weekly():
    t = read("tone_weekly")
    t["week"] = pd.to_datetime(t["week"])
    # period averages from Table 4 of the report (thread-clustered, weight 1/sqrt(thread size))
    avg = {("Ukraine", 2019): 2.3, ("Russia", 2019): -41.0, ("Ukraine", 2022): 18.7, ("Russia", 2022): -47.9}
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.5), sharey=True, gridspec_kw={"wspace": 0.06})
    invasion = pd.Timestamp("2022-02-24")
    for ax, year in zip(axes, (2019, 2022)):
        start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year}-12-31")
        for ent, c, cl in (("Ukraine", POS, POS_LIGHT), ("Russia", NEG, NEG_LIGHT)):
            s = t[(t["ent"] == ent) & (t["week"] >= start - pd.Timedelta(days=6)) & (t["week"] <= end)]
            s = s.sort_values("week")
            ax.fill_between(s["week"], s["lo"], s["hi"], color=cl, lw=0, alpha=0.8)
            ax.plot(s["week"], s["net"], color=c, lw=1.8)
            a = avg[(ent, year)]
            x0 = invasion if year == 2022 else start
            ax.plot([x0, end], [a, a], color=c, lw=1, ls=(0, (2, 2)))
            label(ax, end, a + (8.5 if ent == "Ukraine" else -7.5),
                  f"{'wartime ' if year == 2022 else ''}average {signed(a, 1)}", color=c, ha="right",
                  va="bottom" if ent == "Ukraine" else "top", fontsize=7.9)
            if year == 2022:
                label(ax, end + pd.Timedelta(days=6), s["net"].iloc[-6:].mean(), ent, color=c, va="center",
                      fontsize=8.8, weight="bold")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.xaxis.set_major_locator(mpl.dates.MonthLocator(bymonth=[1, 4, 7, 10]))
        ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%b"))
        ax.set_xlim(start - pd.Timedelta(days=4), end + pd.Timedelta(days=4))
        ax.set_title(str(year), color=INK if year == 2022 else MUTED)
    axes[1].axvline(invasion, color=MUTED, lw=0.8, ls=(0, (2, 2)))
    label(axes[1], invasion + pd.Timedelta(days=4), -24, "24 Feb", fontsize=8, color=MUTED, va="center")
    label(axes[1], pd.Timestamp("2022-01-05"), -4, "January:\n+6 to +9", fontsize=7.8, color=POS, va="top",
          linespacing=1.15)
    axes[0].set_ylabel("Net tone (pp), by week")
    axes[0].set_ylim(-62, 32)
    axes[0].yaxis.set_major_formatter(fmt_signed())
    save(fig, "fig07_tone_ukraine_russia")


# ---------------------------------------------------------------- Figure 8: map of tone
A3 = json.load(open(ROOT / "eda_assets" / "eda_config.json", encoding="utf-8"))["entity_iso3"]
VIEW = json.load(open(ROOT / "eda_assets" / "eda_config.json", encoding="utf-8"))["europe_map"]
GEO = json.load(open(ROOT / "eda_assets" / "countries.json", encoding="utf-8"))


def laea(lon, lat, lon0=VIEW["lon0"], lat0=VIEW["lat0"]):
    lam, phi, p0 = np.radians(lon) - np.radians(lon0), np.radians(lat), np.radians(lat0)
    k = np.sqrt(2 / (1 + np.sin(p0) * np.sin(phi) + np.cos(p0) * np.cos(phi) * np.cos(lam)))
    return k * np.cos(phi) * np.sin(lam), k * (np.cos(p0) * np.sin(phi) - np.sin(p0) * np.cos(phi) * np.cos(lam))


def draw_map(ax, values, norm, outline=()):
    for f in GEO["europe"]:
        verts, codes = [], []
        for poly in f["polys"]:
            for ring in poly:
                arr = np.asarray(ring, float)
                x, y = laea(arr[:, 0], arr[:, 1])
                verts += list(zip(x, y))
                codes += [MPath.MOVETO] + [MPath.LINETO] * (len(ring) - 2) + [MPath.CLOSEPOLY]
        v = values.get(f["a3"], np.nan)
        face = DIVERGING(norm(v)) if np.isfinite(v) else GREY_FAINT
        ax.add_patch(PathPatch(MPath(verts, codes), facecolor=face, edgecolor=SURFACE, lw=0.5))
        if f["a3"] in outline:
            ax.add_patch(PathPatch(MPath(verts, codes), facecolor="none", edgecolor=INK, lw=1.1, zorder=4))
        if np.isfinite(v) and f["lx"] is not None:
            lx, ly = laea(np.array([f["lx"]]), np.array([f["ly"]]))
            ax.text(lx[0], ly[0], signed(v), ha="center", va="center", fontsize=6.6, color=INK, zorder=5,
                    path_effects=[patheffects.withStroke(linewidth=2, foreground=SURFACE)], clip_on=True)
    lo1, lo2, la1, la2 = VIEW["extent"]
    lon = np.r_[np.linspace(lo1, lo2, 50), np.full(50, lo2), np.linspace(lo2, lo1, 50), np.full(50, lo1)]
    lat = np.r_[np.full(50, la1), np.linspace(la1, la2, 50), np.full(50, la2), np.linspace(la2, la1, 50)]
    x, y = laea(lon, lat)
    ax.set_xlim(np.percentile(x, 2), np.percentile(x, 98))
    ax.set_ylim(y.min(), y.max())
    ax.set_aspect("equal")
    ax.axis("off")


def fig_map():
    t = read("tone_by_period")
    norm = TwoSlopeNorm(vmin=-30, vcenter=0, vmax=30)
    neighbours = {A3[c] for c in ["Finland", "Lithuania", "Estonia", "Norway", "Poland", "Latvia"]}
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.9), gridspec_kw={"wspace": 0.02})
    for ax, per, title in zip(axes, (0, 2), ("2019", "2022, from 24 February")):
        s = t[(t["per"] == per) & (t["n"] >= 150)]
        vals = {A3[e]: v for e, v in zip(s["ent"], s["net"]) if e in A3}
        draw_map(ax, vals, norm, outline=neighbours)
        ax.set_title(title, color=INK if per == 2 else MUTED, pad=4)
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=DIVERGING)
    cb = fig.colorbar(sm, ax=axes, orientation="horizontal", fraction=0.04, pad=0.02, aspect=50, extend="both")
    cb.set_ticks([-30, -20, -10, 0, 10, 20, 30], labels=[signed(v) for v in (-30, -20, -10, 0, 10, 20, 30)])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8.4, colors=GREY, labelcolor=INK2)
    cb.set_label("Net tone (pp): pink = more negative, green = more positive. Outlined: Finland, Norway, "
                 "the Baltic states and Poland", fontsize=8.4, color=INK2)
    save(fig, "fig08_tone_map")


# ---------------------------------------------------------------- Figure 9: change in tone by country
NEIGH = ["Finland", "Lithuania", "Estonia", "Norway", "Poland", "Latvia"]
SPOIL = ["Hungary", "Belarus", "Iran"]


def fig_tone_change():
    # same method in both tables (1/sqrt(thread size) weights, thread-clustered CIs); the second adds the
    # Baltic states and Norway
    c = pd.concat([pd.read_csv(CHK / "serious_tone_change.csv"), pd.read_csv(CHK / "serious_table4_weights.csv")])
    c = c[c["weight"] == "1/sqrt(thread_n)"].drop_duplicates("ent").set_index("ent")
    keep = ["Hungary", "Russia", "Iran", "Belarus", "India", "France", "China", "NATO", "Latvia", "Norway",
            "Germany", "Estonia", "Lithuania", "Sweden", "Poland", "Finland", "UK", "Israel", "Canada", "Ukraine",
            "Turkey", "USA"]
    c = c.loc[[k for k in keep if k in c.index]].sort_values("change")
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    for i, (e, r) in enumerate(c.iterrows()):
        col = POS if e in NEIGH or e == "Ukraine" else NEG if e in SPOIL or e == "Russia" else GREY
        ax.plot([r["lo"], r["hi"]], [i, i], color=col, lw=1.6, alpha=0.55 if col == GREY else 0.8)
        ax.scatter(r["change"], i, s=44, color=col, zorder=3, edgecolor=SURFACE, lw=1)
        ax.text(r["hi"] + 0.6 if r["change"] >= 0 else r["lo"] - 0.6, i, signed(r["change"], 1), va="center",
                ha="left" if r["change"] >= 0 else "right", fontsize=7.9, color=INK2)
    ax.set_yticks(range(len(c)), c.index)
    for lab in ax.get_yticklabels():
        e = lab.get_text()
        if e in NEIGH + SPOIL + ["Ukraine", "Russia"]:
            lab.set_color(INK)
            lab.set_fontweight("bold")
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlim(-25, 26)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x")
    ax.xaxis.set_major_formatter(fmt_signed())
    ax.set_xlabel("Change in net tone, 2019 → 2022 from 24 February (pp)")
    h = [mpl.lines.Line2D([], [], color=col, marker="o", lw=1.6, ms=6) for col in (POS, NEG, GREY)]
    ax.legend(h, ["warmed: Finland, Norway, the Baltic states, Poland, Ukraine",
               "cooled: Hungary, Belarus, Iran, Russia", "other countries"],
              loc="upper left", handlelength=1.6)
    save(fig, "fig09_tone_change")


# ---------------------------------------------------------------- Figure 10: attention vs tone
OFFSETS = {"Italy": (-6, 6, "right"), "Moldova": (-6, -11, "right"), "EU": (5, -12, "left"), "Japan": (6, 6, "left"),
           "France": (-7, -11, "right"), "China": (7, -10, "left"), "Canada": (-8, 4, "right"),
           "Israel": (0, 10, "center"), "UK": (8, 3, "left"), "Sweden": (8, -8, "left"), "Romania": (0, 9, "center"),
           "Iran": (-8, 4, "right"), "Belarus": (8, 4, "left")}


def fig_attention_tone():
    a = read("attention_by_period").pivot(index="ent", columns="per", values="per_1000")
    t = read("tone_by_period")
    net, n = t.pivot(index="ent", columns="per", values="net"), t.pivot(index="ent", columns="per", values="n")
    top = read("wartime_pairs").head(24)["ent"]
    ok = [e for e in n.index if n.loc[e, 0] >= 150 and n.loc[e, 2] >= 500 and e in set(top) and e in a.index]
    q = pd.DataFrame({"att": a.loc[ok, 2] / a.loc[ok, 0], "dnet": net.loc[ok, 2] - net.loc[ok, 0], "n": n.loc[ok, 2]})
    q = q[q["att"] > 0]
    x = np.log2(q["att"])
    r = np.corrcoef(x, q["dnet"])[0, 1]
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    sizes = 22 + 340 * np.sqrt(q["n"] / q["n"].max())
    for e in q.index:
        col = POS if e in NEIGH else NEG if e in SPOIL else GREY
        ax.scatter(x[e], q.loc[e, "dnet"], s=sizes[e], color=col, alpha=0.9 if col != GREY else 0.75,
                   edgecolor=SURFACE, lw=1.2, zorder=3)
        dx, dy, ha = OFFSETS.get(e, (7, 4, "left"))
        ax.annotate(e, (x[e], q.loc[e, "dnet"]), xytext=(dx, dy), textcoords="offset points", fontsize=8,
                    ha=ha, color=INK if col != GREY else INK2, weight="bold" if col != GREY else "normal",
                    path_effects=HALO)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.axvline(0, color=INK2, lw=0.8)
    xt = [0.25, 0.5, 0.75, 1, 1.5]
    ax.set_xticks(np.log2(xt), [f"×{v:g}" for v in xt])
    ax.set_xlim(np.log2(0.18), np.log2(1.7))
    ax.set_ylim(-23, 25)
    ax.grid(axis="x")
    ax.yaxis.set_major_formatter(fmt_signed())
    ax.set_xlabel("Change in attention: mentions per 1,000 records, 2022 war ÷ 2019 (log scale)")
    ax.set_ylabel("Change in net tone (pp)")
    for hx, hy, txt, ha, va in ((0.01, 0.99, "less attention, warmer", "left", "top"),
                                (0.99, 0.99, "more attention, warmer", "right", "top"),
                                (0.01, 0.01, "less attention, colder", "left", "bottom"),
                                (0.99, 0.01, "more attention, colder", "right", "bottom")):
        ax.text(hx, hy, txt, transform=ax.transAxes, ha=ha, va=va, fontsize=7.8, color=MUTED, style="italic")
    ax.text(0.99, 0.2, f"r = {r:.2f}  (95% CI {MINUS}0.22 to 0.53)", transform=ax.transAxes, ha="right",
            fontsize=8.6, color=INK, weight="bold")
    save(fig, "fig10_attention_vs_tone")


# ---------------------------------------------------------------- Figure 11: upvotes
def fig_upvotes():
    h = pd.read_csv(CHK / "serious_h9.csv")
    h = h[h["method"] == "percentile within subreddit-week"]
    base = h["baseline"].iloc[0]
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    for ent, col, dx in (("Ukraine", POS, -0.11), ("Russia", NEG, 0.11)):
        s = h[h["ent"] == ent].set_index("tone").loc[[-1, 0, 1]]
        xs = np.arange(3) + dx
        ax.errorbar(xs, s["share_top"], yerr=[s["share_top"] - s["lo"], s["hi"] - s["share_top"]], fmt="none",
                    ecolor=col, elinewidth=1.4, capsize=0)
        ax.scatter(xs, s["share_top"], s=62, color=col, edgecolor=SURFACE, lw=1.2, zorder=3, label=f"about {ent}")
        for xi, v in zip(xs, s["share_top"]):
            ax.text(xi + (-0.09 if dx < 0 else 0.09), v, f"{v:.1f}%", va="center", ha="right" if dx < 0 else "left",
                    fontsize=8.4, color=INK)
    ax.axhline(base, color=GREY, lw=1.2, ls=(0, (4, 3)))
    label(ax, 2.45, base + 0.08, "all comments: 10%", ha="right", va="bottom", color=MUTED, fontsize=8)
    ax.set_xticks(range(3), ["negative statement", "neutral statement", "positive statement"])
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(8.3, 12.6)
    ax.set_yticks([9, 10, 11, 12])
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, p: f"{v:.0f}%"))
    ax.set_ylabel("Comments in the top 10%\nof their community and week")
    ax.legend(loc="upper left", handlelength=1, ncol=2)
    save(fig, "fig11_upvotes")


# ---------------------------------------------------------------- Figure 12: tone by community
def fig_communities():
    t = read("tone_by_community")
    names = {"worldnews": "r/worldnews", "europe": "r/europe", "geopolitics": "r/geopolitics",
             "credibledefense": "r/CredibleDefense", "nato": "r/NATO", "ukraine": "r/ukraine",
             "ukrainianconflict": "r/UkrainianConflict"}
    ua = t[t["ent"] == "Ukraine"].set_index("sub").sort_values("net")
    ru = t[t["ent"] == "Russia"].set_index("sub")
    fig, ax = plt.subplots(figsize=(7.0, 3.3))
    for i, sub in enumerate(ua.index):
        for s, col in ((ua.loc[sub], POS), (ru.loc[sub], NEG)):
            ax.plot([s["lo"], s["hi"]], [i, i], color=col, lw=1.6, alpha=0.7)
            ax.scatter(s["net"], i, s=52, color=col, edgecolor=SURFACE, lw=1.1, zorder=3)
        ax.text(ua.loc[sub, "hi"] + 1.2, i, signed(ua.loc[sub, "net"]), va="center", fontsize=8, color=INK2)
        ax.text(ru.loc[sub, "lo"] - 1.2, i, signed(ru.loc[sub, "net"]), va="center", ha="right", fontsize=8, color=INK2)
    ax.set_yticks(range(len(ua)), [names[s] for s in ua.index])
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlim(-62, 34)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x")
    ax.xaxis.set_major_formatter(fmt_signed())
    ax.set_xlabel("Net tone, 2022 from 24 February (pp)")
    label(ax, -45, len(ua) - 0.35, "Russia: " + MINUS + "40 to " + MINUS + "50 everywhere", color=NEG,
          ha="center", va="bottom", fontsize=8.4, weight="bold")
    label(ax, 15, len(ua) - 0.35, "Ukraine: +6 to +25", color=POS, ha="center", va="bottom", fontsize=8.4,
          weight="bold")
    ax.set_ylim(-0.6, len(ua) + 0.3)
    save(fig, "fig12_communities")


# ---------------------------------------------------------------- Figure A1: placebo test
def fig_placebo():
    d = read("daily_2022")
    s = d.assign(date=pd.to_datetime(d["date"])).set_index("date")["records"].asfreq("D", fill_value=0).astype(float)
    events = {"Kharkiv counteroffensive": "2022-09-09", "Russian mobilisation": "2022-09-21",
              "Kherson liberation": "2022-11-11"}
    ev = {k: pd.Timestamp(v) for k, v in events.items()}

    def change(c):
        b, a = s[c - pd.Timedelta(days=5): c - pd.Timedelta(days=1)], s[c + pd.Timedelta(days=1): c + pd.Timedelta(days=5)]
        return (a.mean() - b.mean()) / b.mean() * 100 if len(a) == 5 and len(b) == 5 and b.mean() else None

    runs = {}
    for name, day in ev.items():
        cand = pd.date_range(day - pd.Timedelta(days=85), day - pd.Timedelta(days=6))
        cand = [c for c in cand if all(abs((c - e).days) > 10 for e in ev.values())]
        plc = np.array([v for v in (change(c) for c in cand) if v is not None])
        real = change(day)
        runs[name] = (plc, real, (np.sum(plc >= real) + 1) / (len(plc) + 1))
    # Holm correction over the three events, as in the report
    order = sorted(runs, key=lambda k: runs[k][2])
    holm, running = {}, 0
    for i, k in enumerate(order):
        running = max(running, min(1, runs[k][2] * (len(order) - i)))
        holm[k] = running

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8), gridspec_kw={"wspace": 0.25})
    for ax, name in zip(axes, ev):
        plc, real, p = runs[name]
        counts, _, _ = ax.hist(plc, bins=14, color=GREY_LIGHT, edgecolor=SURFACE, lw=0.8)
        ax.set_ylim(0, counts.max() * 1.75)
        ax.axvline(real, color=ATTN, lw=2)
        ax.set_xlim(right=real + (real - plc.min()) * 0.08)
        label(ax, real, counts.max() * 1.12, f"real: {signed(real)}%  ", color=ATTN_TEXT, ha="right", va="bottom",
              fontsize=8.4, weight="bold")
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
        ax.set_title(name, fontsize=8.8)
        ax.text(0.03, 0.97, f"{len(plc)} placebo dates\np = {p:.3f}\nHolm p = {holm[name]:.3f}",
                transform=ax.transAxes, fontsize=7.6, color=INK2, va="top", linespacing=1.3)
        ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, q: f"{v:.0f}%".replace("-", MINUS)))
        ax.tick_params(axis="x", labelsize=7.8)
        ax.tick_params(axis="y", labelsize=7.8)
    axes[0].set_ylabel("Placebo dates")
    axes[1].set_xlabel("Change in daily volume, 5 days after vs 5 days before")
    save(fig, "figA1_placebo")


# ---------------------------------------------------------------- Figure A2: confusion matrices
def fig_confusion():
    g = pd.read_csv(ROOT / "Data_parsing" / "data" / "reactions" / "gold_predictions_ft2.csv", dtype=str,
                    keep_default_na=False, encoding="utf-8-sig")
    g = g[(g["label"] != "") & (g["pred_ft2"] != "") & (g["pred_base"] != "")]
    cls = ["negative", "neutral", "positive"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), gridspec_kw={"wspace": 0.35})
    for ax, col, title in zip(axes, ("pred_base", "pred_ft2"), ("Ready-made model", "Our fine-tuned model")):
        cm = pd.crosstab(g["label"], g[col]).reindex(index=cls, columns=cls, fill_value=0).to_numpy()
        share = cm / cm.sum(axis=1, keepdims=True)
        acc = np.trace(cm) / cm.sum()
        ax.imshow(share, cmap=SEQ_ATTN, vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{share[i, j]:.0%}\n({cm[i, j]})", ha="center", va="center", fontsize=8.2,
                        color=SURFACE if share[i, j] > 0.55 else INK, linespacing=1.2)
        ax.set_xticks(range(3), cls, fontsize=8.2)
        ax.set_yticks(range(3), cls, fontsize=8.2)
        ax.set_xlabel("Model label")
        ax.grid(False)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(f"{title}: accuracy {acc:.2f}", fontsize=9)
    axes[0].set_ylabel("Human label")
    save(fig, "figA2_confusion")


if __name__ == "__main__":
    for f in (fig_funnel, fig_2019, fig_daily, fig_share, fig_weapons_share, fig_weapons_timeline, fig_tone_weekly,
              fig_map, fig_tone_change, fig_attention_tone, fig_upvotes, fig_communities, fig_placebo, fig_confusion):
        f()
