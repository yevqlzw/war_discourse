"""
Weight sensitivity for the countries in Table 4 of the HW4 report (Nordic and Baltic countries are below the
thresholds of Serious_checks.py, section B). Thread-clustered bootstrap, three record weights.
Run from the repo root:  python Checking_results/Table4_weights.py  ->  Checking_results/Data/serious_table4_weights.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eda_assets.eda_utils import load_data  # noqa: E402

ENTS = ["Ukraine", "Finland", "Poland", "Lithuania", "Estonia", "Norway", "Latvia", "Sweden",
        "Belarus", "Iran", "Hungary", "Russia"]
RNG = np.random.default_rng(2022)

D = load_data()
R, RC = D["R"], D["RC"]
for k in ("MENT", "SUPP", "SAMPLE", "CORE", "FOCUS"):
    D.pop(k, None)
RC = RC[RC["ent"].isin(ENTS) & RC["per"].isin([0, 2])]
rows = RC["row"].to_numpy()
T = pd.DataFrame({"ent": RC["ent"].astype(str).to_numpy(), "per": RC["per"].to_numpy(), "v": RC["v"].to_numpy(float),
                  "thread": R["thread"].to_numpy()[rows], "tn": R["tn"].to_numpy()[rows].astype(float)})
N_THREADS = int(R["thread"].max()) + 1
del RC, rows, D, R

out = []
for wname, w in (("1/sqrt(thread_n)", 1 / np.sqrt(T["tn"])), ("none", np.ones(len(T))), ("1/thread_n", 1 / T["tn"])):
    T["w"] = w
    g = T.groupby(["ent", "per"], sort=True)
    code = g.ngroup().to_numpy().astype(np.int64)
    idx = g.size().index
    n_ = g.size()
    G = len(idx)
    key = T["thread"].to_numpy().astype(np.int64) * G + code
    uk, inv = np.unique(key, return_inverse=True)
    sw, swv = np.bincount(inv, weights=T["w"].to_numpy()), np.bincount(inv, weights=T["w"].to_numpy() * T["v"].to_numpy())
    athr, agrp = uk // G, uk % G
    est = pd.Series(np.bincount(agrp, swv, G) / np.bincount(agrp, sw, G), index=idx)
    reps = []
    for _ in range(400):
        pw = RNG.poisson(1.0, N_THREADS)[athr]
        reps.append(np.bincount(agrp, pw * swv, G) / np.bincount(agrp, pw * sw, G))
    reps = pd.DataFrame(reps, columns=idx)
    for e in ENTS:
        d = (reps[(e, 2)] - reps[(e, 0)]).to_numpy() * 100
        out.append(dict(weight=wname, ent=e, n_2019=int(n_[(e, 0)]), n_war=int(n_[(e, 2)]),
                        net_2019=est[(e, 0)] * 100, net_war=est[(e, 2)] * 100,
                        change=(est[(e, 2)] - est[(e, 0)]) * 100, lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
    print(f"done: {wname}", flush=True)
O = pd.DataFrame(out)
O.to_csv(ROOT / "Checking_results" / "Data" / "serious_table4_weights.csv", index=False)
pd.set_option("display.width", 200)
print(O.round(1).to_string(index=False))
print()
print(O.pivot(index="ent", columns="weight", values="change").round(1).to_string())
