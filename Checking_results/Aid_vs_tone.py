"""
Does the tone towards a country follow what it did? Net tone vs. bilateral aid to Ukraine.

Aid: Kiel Ukraine Support Tracker, Trebesch et al. (2023), Kiel Working Paper 2218, Figure 5
"Bilateral commitments in percent of donor country GDP", commitments 24 Jan 2022 - 15 Jan 2023.
The figure prints no numbers, so the values below were read from the bar lengths (page 27 of the PDF
rendered at 400 dpi, scale from the 0.2-step grid lines; reading error about +-0.003 pp of GDP).
Check: the paper's text gives the US "around 0.37 percent"; the bar reads 0.366. India and China have no
visible bar (< 0.003) and are set to 0. Rank-based statistics below use only the order of the bars.

Tone: thread-clustered net tone from Serious_checks.py (serious_tone_boot.csv) and Table4_weights.py
(serious_table4_weights.csv), main weight 1/sqrt(thread_n). Countries: those in the report's tone analysis
that are also donors in the tracker (organisations and non-donors such as Belarus or Iran are not in it).
Run from the repo root:  python Checking_results/Aid_vs_tone.py  ->  Checking_results/Data/aid_vs_tone.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "Checking_results" / "Data"
RNG = np.random.default_rng(2023)

AID_PCT_GDP = {   # Kiel KWP 2218, Figure 5 (read from bar lengths)
    "Estonia": 1.070, "Latvia": 0.975, "Lithuania": 0.651, "Poland": 0.625, "USA": 0.366, "Bulgaria": 0.360,
    "Norway": 0.358, "UK": 0.316, "Canada": 0.255, "Czechia": 0.242, "Slovakia": 0.222, "Portugal": 0.212,
    "Denmark": 0.212, "Germany": 0.166, "Netherlands": 0.161, "Sweden": 0.156, "Austria": 0.150,
    "Finland": 0.131, "Slovenia": 0.119, "Luxembourg": 0.112, "Greece": 0.101, "France": 0.066, "Italy": 0.055,
    "Belgium": 0.048, "Croatia": 0.046, "Australia": 0.032, "Switzerland": 0.032, "Hungary": 0.031,
    "Spain": 0.031, "Japan": 0.020, "Ireland": 0.016, "Cyprus": 0.012, "Malta": 0.011, "Taiwan": 0.010,
    "New Zealand": 0.010, "Turkey": 0.007, "South Korea": 0.005, "Romania": 0.004, "India": 0.0, "China": 0.0,
}

a = pd.read_csv(DATA / "serious_tone_boot.csv")
a = a[a["weight"] == "1/sqrt(thread_n)"].pivot(index="ent", columns="period", values="net")
b = pd.read_csv(DATA / "serious_table4_weights.csv")
b = b[b["weight"] == "1/sqrt(thread_n)"].set_index("ent")[["net_2019", "net_war"]]
b.columns = ["2019", "2022_war"]
tone = pd.concat([a[["2019", "2022_war"]], b[~b.index.isin(a.index)]])
df = tone.join(pd.Series(AID_PCT_GDP, name="aid_pct_gdp"), how="inner")
df["change"] = df["2022_war"] - df["2019"]
df = df.sort_values("aid_pct_gdp", ascending=False)


def spearman(x, y):
    return pd.Series(x).rank().corr(pd.Series(y).rank())


def test(x, y, n_perm=20000, n_boot=20000):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = spearman(x, y)
    perm = np.array([spearman(x, RNG.permutation(y)) for _ in range(n_perm)])
    p = (1 + (np.abs(perm) >= abs(rho)).sum()) / (n_perm + 1)
    bs = []
    for _ in range(n_boot):
        i = RNG.integers(0, len(x), len(x))
        if len(np.unique(x[i])) > 2 and len(np.unique(y[i])) > 2:
            bs.append(spearman(x[i], y[i]))
    return rho, np.percentile(bs, 2.5), np.percentile(bs, 97.5), p


rows = []
for label, col in (("net tone 2019 (before the aid)", "2019"), ("net tone 2022 from 24 Feb", "2022_war"),
                   ("change 2019 -> 2022 war", "change")):
    rho, lo, hi, p = test(df["aid_pct_gdp"], df[col])
    rows.append(dict(outcome=label, n=len(df), spearman=rho, lo=lo, hi=hi, p_perm=p))
# the same without the two Asian non-supporters (India, China), whose low tone could drive the result alone
sub = df.drop(index=[c for c in ("India", "China") if c in df.index])
for label, col in (("net tone 2022 from 24 Feb (without India, China)", "2022_war"),
                   ("change 2019 -> 2022 war (without India, China)", "change")):
    rho, lo, hi, p = test(sub["aid_pct_gdp"], sub[col])
    rows.append(dict(outcome=label, n=len(sub), spearman=rho, lo=lo, hi=hi, p_perm=p))
RES = pd.DataFrame(rows)

pd.set_option("display.width", 200)
print(df.round(3).to_string())
print()
print(RES.round(3).to_string(index=False))
df.to_csv(DATA / "aid_vs_tone.csv")
RES.to_csv(DATA / "aid_vs_tone_tests.csv", index=False)
