"""
Step 1 of the HW4 figures: read the data once and save the small tables the figures are drawn from.
Run from the repo root (needs Data_parsing/data/reddit_ukraine_support.csv or its cache):
    python hw4_report/figure_data.py          -> hw4_report/figure_data/*.csv
Step 2 (fast, no data needed):  python hw4_report/build_figures.py

All confidence intervals are 95% intervals from a Poisson bootstrap over threads (records of one
thread are not independent), with records weighted by 1/sqrt(thread size) as everywhere in the report.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eda_assets.eda_utils import load_data, net_table, CFG  # noqa: E402

OUT = Path(__file__).resolve().parent / "figure_data"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(2022)
B = 300

D = load_data()
R, RC, FOCUS, N_CORE = D["R"], D["RC"], D["FOCUS"], D["N_CORE"]
thread = R["thread"].to_numpy()


def save(df, name):
    df.to_csv(OUT / f"{name}.csv", index=False)
    print(f"{name}.csv  {len(df)} rows")


def cluster_ci(df, keys):
    """Net tone (pp) by keys with a thread-clustered bootstrap CI."""
    rows = []
    for k, g in df.groupby(keys, observed=True):
        codes, _ = pd.factorize(thread[g["row"].to_numpy()])
        w, v = g["w"].to_numpy(float), g["v"].to_numpy(float)
        n_thr = codes.max() + 1
        sw, swv = np.bincount(codes, w, n_thr), np.bincount(codes, w * v, n_thr)
        boots = []
        for _ in range(B // 50):
            m = rng.poisson(1.0, (50, n_thr))
            boots.append((m @ swv) / (m @ sw))
        boots = np.concatenate(boots)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        k = k if isinstance(k, tuple) else (k,)
        rows.append(dict(zip(keys, k), n=len(g), threads=n_thr, net=swv.sum() / sw.sum() * 100, lo=lo * 100, hi=hi * 100))
    return pd.DataFrame(rows)


# 1. daily volume in 2022 (all records, as in the event tests)
d = R.loc[R["year"] == 2022, "date"].value_counts().sort_index()
save(pd.DataFrame({"date": d.index.strftime("%Y-%m-%d"), "records": d.to_numpy()}), "daily_2022")

# 2. weekly records in 2019, US domestic politics vs the rest
r19 = R.loc[R["per"] == 0, ["week", "usd"]]
w19 = r19.groupby(["week", "usd"]).size().unstack(fill_value=0).rename(columns={0: "other", 1: "us_domestic"})
save(w19.reset_index().assign(week=lambda x: x["week"].dt.strftime("%Y-%m-%d")), "weekly_2019")
del r19

# 3. share of each community's total activity that is about Ukraine, by month
g = R.groupby(["sub", "year", "mon"], observed=True).agg(records=("smt", "size"), total=("smt", "first")).reset_index()
save(g.assign(sub=g["sub"].astype(str)), "share_of_activity")

# 4. weapon names per 1,000 core records, by week of 2022
kw = ["stinger", "nlaw", "javelin", "howitzers", "bayraktar", "himars", "jets", "tanks", "shahed", "patriot"]
cols = ["week"] + [f"kw_{k}" for k in kw]
mask = ((R["year"] == 2022) & R["core"]).to_numpy()
X = R.loc[mask, cols]
wk = X.groupby("week")[[f"kw_{k}" for k in kw]].sum()
wk.columns = kw
wk.insert(0, "core_records", X.groupby("week").size())
save(wk.reset_index().assign(week=lambda x: x["week"].dt.strftime("%Y-%m-%d")), "weapons_weekly")
del X

# 5. monthly net tone towards Ukraine and Russia, 2019 and 2022
UR = RC[RC["ent"].isin(["Ukraine", "Russia"]) & RC["year"].isin([2019, 2022])].copy()
UR["ent"] = UR["ent"].astype(str)
save(cluster_ci(UR, ["ent", "year", "mon"]), "tone_monthly")

# 5b. the same by week (the monthly point for February mixes days before and after 24 February)
UR["week"] = R["week"].to_numpy()[UR["row"].to_numpy()]
wk = cluster_ci(UR, ["ent", "week"])
save(wk.assign(week=pd.to_datetime(wk["week"]).dt.strftime("%Y-%m-%d")), "tone_weekly")

# 6. net tone towards Ukraine and Russia in each community, wartime
save(cluster_ci(UR[UR["per"] == 2], ["sub", "ent"]).assign(sub=lambda x: x["sub"].astype(str)), "tone_by_community")
del UR

# 7. net tone of every entity by period (for the map and the scatter), simple SE is enough here
PT = net_table(RC, ["ent", "per"]).reset_index()
PT["ent"] = PT["ent"].astype(str)
PT["net"] *= 100
save(PT[["ent", "per", "n", "net"]], "tone_by_period")

# 8. attention: countries in focus per 1,000 core records, by period
att = FOCUS.groupby(["ent", "per"], observed=True).size().reset_index(name="mentions")
att["ent"] = att["ent"].astype(str)
att["per_1000"] = att["mentions"] / att["per"].map(N_CORE) * 1000
save(att, "attention_by_period")

# 9. top countries in wartime (for the selection used in the scatter): labelled pairs in wartime
TT = net_table(RC[RC["per"] == 2], ["ent"]).reset_index()
TT["ent"] = TT["ent"].astype(str)
save(TT[["ent", "n"]].sort_values("n", ascending=False), "wartime_pairs")
