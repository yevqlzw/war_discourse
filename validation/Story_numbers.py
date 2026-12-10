"""
Numbers quoted in the HW4 storytelling section that were shown only in HW3 figures.
Run from the repo root:  python validation/Story_numbers.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis.eda_assets.eda_utils import load_data, net_table  # noqa: E402

pd.set_option("display.width", 200)
D = load_data()
R, CORE, FOCUS, RC = D["R"], D["CORE"], D["FOCUS"], D["RC"]
N_CORE = D["N_CORE"]
DAYS = {0: 365, 1: 54, 2: 311}

# ---------------------------------------------------------------- 1. rhythm of 2022
print("\n=== 1. Daily volume in 2022")
d22 = R[R["year"] == 2022].groupby("date").size()
roll = d22.rolling(7, center=True).mean()
peak_day = d22.idxmax()
print(f"Peak day: {peak_day.date()} with {d22.max():,} records; 7-day peak {roll.max():,.0f} on {roll.idxmax().date()}")
after = roll[roll.index > roll.idxmax()]
half = after[after < roll.max() / 2]
print(f"7-day average first below half of its peak: {half.index[0].date()} "
      f"({(half.index[0] - roll.idxmax()).days} days after the peak)")
print(f"Pre-war Jan 2022 daily mean: {d22[d22.index < '2022-02-01'].mean():,.0f}; "
      f"1-23 Feb: {d22[(d22.index >= '2022-02-01') & (d22.index < '2022-02-24')].mean():,.0f}")
print(f"December 2022 daily mean: {d22[d22.index >= '2022-12-01'].mean():,.0f} vs 2019 daily mean "
      f"{(R['per'] == 0).sum() / 365:,.0f}")
mon = R[R["year"] == 2022].groupby("mon").size() / R[R["year"] == 2022].groupby("mon")["date"].nunique()
print("Records per day by month 2022:", mon.round(0).astype(int).to_dict())

# ---------------------------------------------------------------- 2. communities
print("\n=== 2. Share of records by subreddit and period (%)")
print((R.groupby(["per", "sub"], observed=True).size().unstack(0).pipe(lambda t: t / t.sum() * 100)).round(1).to_string())
print("\nShare of each subreddit's ALL activity that is about Ukraine (records / subreddit_month_total), %")
g = R.groupby(["sub", "year", "mon"], observed=True).agg(n=("smt", "size"), tot=("smt", "first")).reset_index()
g = g[(g["year"] == 2019) | ((g["year"] == 2022) & (g["mon"] >= 3))]       # full months only
s = g.groupby(["sub", "year"], observed=True)[["n", "tot"]].sum()
print((s["n"] / s["tot"] * 100).unstack().round(2).to_string())

# ---------------------------------------------------------------- 3. US politics in 2019
print("\n=== 3. US-domestic share of 2019 records by month (%)")
r19 = R[R["per"] == 0]
print((r19.groupby("mon")["usd"].mean() * 100).round(1).to_dict())
print("Leader mentions per 1,000 records:", {p: (R[R['per'] == p][["kw_trump", "kw_putin", "kw_zelensky", "kw_biden"]].mean()
                                               * 1000).round(1).to_dict() for p in (0, 2)})

# ---------------------------------------------------------------- 4. attention to countries
print("\n=== 4. Countries in focus: mentions per 1,000 core records")
rate = FOCUS.groupby(["ent", "per"], observed=True).size().unstack().div(N_CORE, axis=1) * 1000
rate.columns = ["2019", "2022_pre", "2022_war"]
top = rate.sort_values("2022_war", ascending=False).head(22)
print(top.round(1).to_string())
print("\nTop 5 countries in focus by month, 2022 (without Ukraine, Russia)")
F22 = FOCUS[(FOCUS["year"] == 2022) & ~FOCUS["ent"].isin(["Ukraine", "Russia"])]
for m, grp in F22.groupby("mon"):
    vc = grp["ent"].value_counts().head(5)
    print(f"  {m:>2}: " + ", ".join(f"{e} {v:,}" for e, v in vc.items()))

# ---------------------------------------------------------------- 5. attention vs tone (H8)
print("\n=== 5. Change in attention vs change in tone")
PT = net_table(RC, ["ent", "per"])
nn, net = PT["n"].unstack(), PT["net"].unstack() * 100
TT = net_table(RC[RC["per"] == 2], ["ent"])
ok = nn[(nn[0] >= 150) & (nn[2] >= 500)].index
ok = [e for e in ok if e in TT.nlargest(24, "n").index and e in rate.index]
q = pd.DataFrame({"att": rate.loc[ok, "2022_war"] / rate.loc[ok, "2019"], "dnet": net.loc[ok, 2] - net.loc[ok, 0]})
q = q.replace([np.inf, -np.inf], np.nan).dropna()
q = q[q["att"] > 0]
r = np.corrcoef(np.log2(q["att"]), q["dnet"])[0, 1]
rho = q["att"].rank().corr(q["dnet"].rank())
print(f"{len(q)} countries: Pearson r = {r:.2f}, Spearman rho = {rho:.2f}")
print(q.assign(att=q["att"].round(2), dnet=q["dnet"].round(1)).sort_values("dnet").to_string())

# ---------------------------------------------------------------- 6. tone over time and by community
print("\n=== 6. Net tone towards Ukraine and Russia by month (pp)")
UR = RC[RC["ent"].isin(["Ukraine", "Russia"])].copy()
UR["ent"] = UR["ent"].astype(str)
m = net_table(UR, ["ent", "year", "mon"])["net"].unstack(0) * 100
print(m.round(1).to_string())
print("\nNet tone by subreddit, wartime (pp)")
W = UR[UR["per"] == 2]
print((net_table(W, ["sub", "ent"])["net"].unstack() * 100).round(1).to_string())

# ---------------------------------------------------------------- 7. weapons timeline
print("\n=== 7. Weapon names: peak month in 2022 (per 1,000 records)")
c22 = CORE[CORE["year"] == 2022]
wk = ["javelin", "nlaw", "stinger", "bayraktar", "howitzers", "himars", "shahed", "patriot", "tanks", "jets"]
wm = c22.groupby("mon")[[f"kw_{w}" for w in wk]].mean() * 1000
for w in wk:
    col = wm[f"kw_{w}"]
    print(f"  {w:>10}: peak month {col.idxmax():>2} ({col.max():.1f}); 2019 rate "
          f"{CORE.loc[CORE['per'] == 0, f'kw_{w}'].mean() * 1000:.2f}")
