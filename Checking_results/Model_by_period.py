"""
Does the tone model err in the same way in 2019 and 2022? Accuracy and net bias (model net tone minus human net
tone) on the hand-labelled gold pairs, by period and target group, with a bootstrap CI for the difference in bias
between 2019 and wartime. Run from the repo root:  python Checking_results/Model_by_period.py
-> Checking_results/Data/model_by_period.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
GOLD = ROOT / "Data_parsing" / "data" / "reactions" / "gold_predictions_ft2.csv"
OUT = ROOT / "Checking_results" / "Data" / "model_by_period.csv"
LAB = {"negative": -1, "neutral": 0, "positive": 1}

g = pd.read_csv(GOLD, dtype=str, keep_default_na=False, encoding="utf-8-sig")
g = g[(g["label"] != "") & (g["pred_ft2"] != "")].copy()
g["y"], g["m"] = g["label"].map(LAB), g["pred_ft2"].map(LAB)
g["group"] = np.where(g["target"].isin(["Ukraine", "Russia"]), g["target"], "other countries")

rows = []
for keys, s in [(("all", p), s) for p, s in g.groupby("period")] + list(g.groupby(["group", "period"])):
    rows.append(dict(group=keys[0], period=keys[1], pairs=len(s), accuracy=(s["y"] == s["m"]).mean(),
                     human_net=s["y"].mean() * 100, model_net=s["m"].mean() * 100,
                     bias=(s["m"].mean() - s["y"].mean()) * 100))
t = pd.DataFrame(rows)

rng = np.random.default_rng(1)
a, b = g[g["period"] == "2019"], g[g["period"] == "2022_war"]
diff = (a["m"] - a["y"]).mean() * 100 - (b["m"] - b["y"]).mean() * 100
boot = [((a.sample(frac=1, replace=True, random_state=rng.integers(1e9)).eval("m - y").mean()
          - b.sample(frac=1, replace=True, random_state=rng.integers(1e9)).eval("m - y").mean()) * 100)
        for _ in range(4000)]
lo, hi = np.percentile(boot, [2.5, 97.5])
t = pd.concat([t, pd.DataFrame([dict(group="all", period="bias 2019 - bias war", bias=diff, ci_low=lo, ci_high=hi)])])
t.to_csv(OUT, index=False)
print(t.round(2).to_string(index=False))
