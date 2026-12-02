"""
Is "sympathy stays" a change in tone, or a change in who kept writing?

After March 2022 attention faded, and the war-dedicated communities (the warmest towards Ukraine) took a
larger share of the conversation. A stable overall tone could therefore come from a changing mix of
communities rather than from a lasting change of tone. Three checks:

  1. weekly net tone towards Ukraine and Russia inside r/worldnews (a broad audience, not self-selected);
  2. the change 2019 -> wartime inside every community (Simpson's paradox check);
  3. the wartime tone re-weighted to the 2019 mix of communities.

Tone is net tone in pp, records weighted by 1/sqrt(thread size); CIs are 95% thread-clustered bootstrap
intervals, as everywhere in the report.
Run from the repo root:  python Checking_results/Composition_check.py
-> Checking_results/Data/composition_weekly_worldnews.csv, composition_by_community.csv,
   composition_reweighted.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eda_assets.eda_utils import load_data  # noqa: E402

OUT = ROOT / "Checking_results" / "Data"
rng = np.random.default_rng(7)
B = 300

D = load_data()
R, RC = D["R"], D["RC"]
thread = R["thread"].to_numpy()
week = R["week"].to_numpy()
UR = RC[RC["ent"].isin(["Ukraine", "Russia"]) & RC["year"].isin([2019, 2022])].copy()
UR["ent"] = UR["ent"].astype(str)
UR["sub"] = UR["sub"].astype(str)
UR["thread"] = thread[UR["row"].to_numpy()]
UR["week"] = week[UR["row"].to_numpy()]
UR["period"] = UR["per"].map({0: "2019", 1: "2022_pre", 2: "2022_war"})


def thread_sums(g):
    codes, _ = pd.factorize(g["thread"])
    k = codes.max() + 1
    w, v = g["w"].to_numpy(float), g["v"].to_numpy(float)
    return np.bincount(codes, w, k), np.bincount(codes, w * v, k)


def net_ci(g):
    sw, swv = thread_sums(g)
    boots = []
    for _ in range(B // 50):
        m = rng.poisson(1.0, (50, len(sw)))
        boots.append((m @ swv) / (m @ sw))
    lo, hi = np.percentile(np.concatenate(boots), [2.5, 97.5])
    return swv.sum() / sw.sum() * 100, lo * 100, hi * 100, len(g)


def change_ci(a, b):
    """Change in net tone from a to b, CI from independent thread bootstraps of the two periods."""
    out = []
    for g in (a, b):
        sw, swv = thread_sums(g)
        m = rng.poisson(1.0, (B, len(sw)))
        out.append((m @ swv) / (m @ sw))
    d = (out[1] - out[0]) * 100
    return np.percentile(d, [2.5, 97.5])


# 1. weekly tone inside r/worldnews
rows = []
W = UR[UR["sub"] == "worldnews"]
for (ent, wk), g in W.groupby(["ent", "week"]):
    net, lo, hi, n = net_ci(g)
    rows.append(dict(ent=ent, week=pd.Timestamp(wk).strftime("%Y-%m-%d"), n=n, net=net, lo=lo, hi=hi))
wk = pd.DataFrame(rows)
wk.to_csv(OUT / "composition_weekly_worldnews.csv", index=False)

# 2. change 2019 -> wartime inside every community
rows = []
for (ent, sub), g in UR.groupby(["ent", "sub"]):
    a, b = g[g["period"] == "2019"], g[g["period"] == "2022_war"]
    if len(a) < 100 or len(b) < 100:
        continue
    n19, _, _, _ = net_ci(a)
    nwar, _, _, _ = net_ci(b)
    lo, hi = change_ci(a, b)
    rows.append(dict(ent=ent, sub=sub, n2019=len(a), nwar=len(b), net2019=n19, netwar=nwar, change=nwar - n19,
                     lo=lo, hi=hi))
bc = pd.DataFrame(rows)
bc.to_csv(OUT / "composition_by_community.csv", index=False)

# 3. wartime tone re-weighted to the 2019 mix of communities (and the change computed on the fixed mix)
rows = []
for ent, g in UR.groupby("ent"):
    mix = {}
    for p in ("2019", "2022_war"):
        s = g[g["period"] == p]
        sw = s.groupby("sub")["w"].sum()
        mix[p] = sw / sw.sum()
    tone = g[g["period"].isin(["2019", "2022_war"])].groupby(["period", "sub"]).apply(
        lambda s: (s["w"] * s["v"]).sum() / s["w"].sum() * 100, include_groups=False).unstack(0)
    subs = tone.dropna().index
    w19 = mix["2019"].reindex(subs).fillna(0)
    w19 /= w19.sum()
    wwar = mix["2022_war"].reindex(subs).fillna(0)
    wwar /= wwar.sum()
    rows.append(dict(ent=ent,
                     net2019=float((tone.loc[subs, "2019"] * w19).sum()),
                     netwar_actual_mix=float((tone.loc[subs, "2022_war"] * wwar).sum()),
                     netwar_2019_mix=float((tone.loc[subs, "2022_war"] * w19).sum()),
                     share_dedicated_2019=float(mix["2019"].reindex(["ukraine", "ukrainianconflict"]).fillna(0).sum()),
                     share_dedicated_war=float(mix["2022_war"].reindex(["ukraine", "ukrainianconflict"]).fillna(0).sum())))
rw = pd.DataFrame(rows)
rw.to_csv(OUT / "composition_reweighted.csv", index=False)

pd.set_option("display.width", 200)
w = wk.assign(week=pd.to_datetime(wk["week"]))
for ent in ("Ukraine", "Russia"):
    s = w[w["ent"] == ent]
    y19 = s[s["week"].dt.year == 2019]
    jan = s[(s["week"] >= "2022-01-03") & (s["week"] < "2022-02-14")]
    war = s[s["week"] >= "2022-02-28"]
    inv = s[s["week"] == pd.Timestamp("2022-02-21")]
    early = s[(s["week"] >= "2022-03-01") & (s["week"] < "2022-06-01")]
    late = s[(s["week"] >= "2022-10-01") & (s["week"] <= "2022-12-31")]
    print(f"r/worldnews, {ent}: 2019 weekly mean {y19['net'].mean():+.1f} (range {y19['net'].min():+.1f} to "
          f"{y19['net'].max():+.1f}); Jan-mid Feb 2022 {jan['net'].mean():+.1f}; invasion week "
          f"{inv['net'].iloc[0]:+.1f}; war weeks {war['net'].min():+.1f} to {war['net'].max():+.1f}; "
          f"Mar-May {early['net'].mean():+.1f} vs Oct-Dec {late['net'].mean():+.1f}")
print("\nChange 2019 -> wartime inside each community (pp, thread-clustered 95% CI)")
print(bc.round(1).to_string(index=False))
print("\nWartime tone re-weighted to the 2019 mix of communities")
print(rw.round(3).to_string(index=False))
