"""
Checks for the "serious" review points of the HW3 analysis, used as evidence in the HW4 report.
Run from the repo root:  python Checking_results/Serious_checks.py
Writes Checking_results/Data/serious_*.csv and prints a report.

  A. Event tests: Bucha added to the three autumn events, Holm correction for multiple tests
     (volume: 4 tests; tone: 4 events x Ukraine/Russia = 8 tests).
  B. Net tone with thread-clustered bootstrap CIs (records of one thread are not independent)
     and sensitivity to the record weight (1, 1/sqrt(thread_n), 1/thread_n).
  C. H8: correlation between change in attention and change in tone, with a bootstrap CI.
  D. H9: upvotes by tone with thread-clustered CIs; percentile within thread instead of
     subreddit-week; standardisation by comment length.
  E. Tone model: accuracy by country on the 389 gold pairs; net tone corrected for
     misclassification with the gold confusion matrix.
  F. H4: top-1% thread share compared on equal numbers of threads per period.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eda_assets.eda_utils import load_data, net_table  # noqa: E402

OUT = ROOT / "Checking_results" / "Data"
PER_NAME = {0: "2019", 1: "2022_pre", 2: "2022_war"}
RNG = np.random.default_rng(2022)
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 200)


def head(t):
    print("\n" + "=" * 100 + f"\n{t}\n" + "=" * 100, flush=True)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(p) - k) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def thread_boot(df, keys, val, wcol, B, n_threads):
    """Weighted mean of `val` by `keys`, with a Poisson bootstrap over threads.

    One Poisson(1) weight per thread and replicate, shared by all groups, so differences between
    groups (e.g. 2022 war minus 2019 for one country) get correct bootstrap intervals."""
    g = df.groupby(keys, observed=True, sort=True)
    gcode = g.ngroup().to_numpy().astype(np.int64)
    index = g.size().index
    del g
    G = len(index)
    w = np.ones(len(df)) if wcol is None else df[wcol].to_numpy(float)
    v = df[val].to_numpy(float)
    key = df["thread"].to_numpy().astype(np.int64) * G + gcode
    uk, inv = np.unique(key, return_inverse=True)
    sw = np.bincount(inv, weights=w)
    swv = np.bincount(inv, weights=w * v)
    athr, agrp = uk // G, uk % G
    del key, inv, uk
    est = np.bincount(agrp, swv, G) / np.bincount(agrp, sw, G)
    reps = np.empty((B, G))
    for b in range(B):
        pw = RNG.poisson(1.0, n_threads)[athr]
        reps[b] = np.bincount(agrp, pw * swv, G) / np.bincount(agrp, pw * sw, G)
    return pd.Series(est, index=index), pd.DataFrame(reps, columns=index)


def ci(reps, lo=2.5, hi=97.5):
    return np.nanpercentile(reps, lo, axis=0), np.nanpercentile(reps, hi, axis=0)


# ================================================================================ load
head("Loading data")
D = load_data()
R, RC, FOCUS = D["R"], D["RC"], D["FOCUS"]
N_CORE, REACTIONS_DIR = D["N_CORE"], D["REACTIONS_DIR"]
for k in ("MENT", "SUPP", "SAMPLE", "CORE"):
    D.pop(k, None)
assert R.index[0] == 0 and R.index[-1] == len(R) - 1 and R.index.is_monotonic_increasing
N_THREADS = int(R["thread"].max()) + 1
rows = RC["row"].to_numpy()
RC = RC[["row", "ent", "v", "per", "type", "w"]].copy()
RC["thread"] = R["thread"].to_numpy()[rows]
RC["tn"] = R["tn"].to_numpy()[rows]
RC["date"] = R["date"].to_numpy()[rows]
RC["w1"] = (1.0 / RC["tn"].clip(lower=1)).astype(np.float32)
RC["ent"] = RC["ent"].astype(str)
del rows
print(f"{len(R):,} records, {len(RC):,} tone pairs, {N_THREADS:,} thread codes")

# ================================================================================ A. events
head("A. Event spikes and tone shifts vs placebo dates (5-day windows, placebo dates from the 90 days before)")
WINDOW, BASELINE_DAYS = 5, 90
INVASION = pd.Timestamp("2022-02-24")
EVENTS = {"Bucha massacre revealed": "2022-04-03", "Kharkiv counteroffensive": "2022-09-09",
          "Russian mobilisation": "2022-09-21", "Kherson liberation": "2022-11-11"}
EV = {k: pd.Timestamp(v) for k, v in EVENTS.items()}
EXCLUDE = list(EV.values()) + [INVASION]


def change(series, center, pct):
    b = series.loc[center - pd.Timedelta(days=WINDOW): center - pd.Timedelta(days=1)]
    a = series.loc[center + pd.Timedelta(days=1): center + pd.Timedelta(days=WINDOW)]
    if len(b) != WINDOW or len(a) != WINDOW or b.isna().any() or a.isna().any():
        return np.nan
    return (a.mean() - b.mean()) / b.mean() * 100 if pct else (a.mean() - b.mean()) * 100


def placebo(series, event, pct):
    cands = pd.date_range(event - pd.Timedelta(days=BASELINE_DAYS - WINDOW), event - pd.Timedelta(days=1 + WINDOW))
    vals = [change(series, c, pct) for c in cands if all(abs((c - e).days) > 2 * WINDOW for e in EXCLUDE)]
    return np.array([x for x in vals if np.isfinite(x)])


R22 = R[R["date"].dt.year == 2022]
daily = R22.groupby("date").size().astype(float)
daily = daily.reindex(pd.date_range("2022-01-01", "2022-12-31"), fill_value=0)
del R22
ua_ru = RC[(RC["per"] > 0) & RC["ent"].isin(["Ukraine", "Russia"])]
dt = ua_ru.groupby(["ent", "date"]).apply(lambda t: np.average(t["v"], weights=t["w"]), include_groups=False)
del ua_ru

ev_rows = []
for name, d in EV.items():
    real = change(daily, d, True)
    pl = placebo(daily, d, True)
    ev_rows.append(dict(test="volume", event=name, date=d.date(), country="all", change=real, unit="%",
                        n_placebo=len(pl), placebo_median=np.median(pl), placebo_p95=np.percentile(pl, 95),
                        p=(1 + (pl >= real).sum()) / (len(pl) + 1), p_kind="upper tail"))
for name, d in EV.items():
    for e in ("Ukraine", "Russia"):
        s = dt.loc[e].reindex(pd.date_range("2022-01-01", "2022-12-31"))
        real = change(s, d, False)
        pl = placebo(s, d, False)
        ev_rows.append(dict(test="tone", event=name, date=d.date(), country=e, change=real, unit="pp",
                            n_placebo=len(pl), placebo_median=np.median(pl), placebo_p95=np.percentile(np.abs(pl), 95),
                            p=(1 + (np.abs(pl) >= abs(real)).sum()) / (len(pl) + 1), p_kind="two-sided"))
EVT = pd.DataFrame(ev_rows)
for t in ("volume", "tone"):
    m = EVT["test"] == t
    EVT.loc[m, "p_holm"] = holm(EVT.loc[m, "p"])
    m3 = m & (EVT["event"] != "Bucha massacre revealed")
    EVT.loc[m3, "p_holm_without_bucha"] = holm(EVT.loc[m3, "p"])
print(EVT.round(3).to_string(index=False))
print("placebo_p95 for tone = 95th percentile of |placebo change|.")
EVT.to_csv(OUT / "serious_events.csv", index=False)

# ================================================================================ B. tone with clustered CIs
head("B. Net tone (pp) with thread-clustered bootstrap 95% CIs; sensitivity to the record weight")
cnt_all = RC.groupby(["ent", "per"]).size().unstack(fill_value=0)
war_top = cnt_all[2].nlargest(24).index
OK = cnt_all[(cnt_all[0] >= 150) & (cnt_all[2] >= 500)].index.intersection(war_top)
OK = OK.union(pd.Index(["Ukraine", "Russia"]))
print(f"{len(OK)} countries/organisations (>=150 pairs in 2019, >=500 in war, top-24 in war): {', '.join(OK)}")
T = RC[RC["ent"].isin(OK)]

tone_rows, chg_rows, BOOT = [], [], {}
for wname, wcol, B in (("1/sqrt(thread_n)", "w", 400), ("none", None, 200), ("1/thread_n", "w1", 200)):
    est, reps = thread_boot(T, ["ent", "per"], "v", wcol, B, N_THREADS)
    BOOT[wname] = (est, reps)
    lo, hi = ci(reps)
    for (e, p), x, l, h in zip(est.index, est.to_numpy(), lo, hi):
        tone_rows.append(dict(weight=wname, ent=e, period=PER_NAME[p], n=int(cnt_all.loc[e, p]),
                              net=x * 100, lo=l * 100, hi=h * 100))
    for e in OK:
        if (e, 0) in est.index and (e, 2) in est.index:
            dif = (reps[(e, 2)] - reps[(e, 0)]).to_numpy()
            chg_rows.append(dict(weight=wname, ent=e, change=(est[(e, 2)] - est[(e, 0)]) * 100,
                                 lo=np.percentile(dif, 2.5) * 100, hi=np.percentile(dif, 97.5) * 100))
    print(f"  bootstrap done: weight {wname}", flush=True)
TONE = pd.DataFrame(tone_rows)
CHG = pd.DataFrame(chg_rows)
naive = net_table(T[T["ent"].isin(["Ukraine", "Russia"])], ["ent", "per"])
TONE = TONE.merge(pd.DataFrame({"ent": [i[0] for i in naive.index], "period": [PER_NAME[i[1]] for i in naive.index],
                                "naive_lo": (naive["net"] - 1.96 * naive["se"]).to_numpy() * 100,
                                "naive_hi": (naive["net"] + 1.96 * naive["se"]).to_numpy() * 100,
                                "weight": "1/sqrt(thread_n)"}),
                  on=["ent", "period", "weight"], how="left")
print("\nUkraine and Russia (main weight 1/sqrt(thread_n)); naive = old record-level CI:")
print(TONE[TONE["ent"].isin(["Ukraine", "Russia"]) & (TONE["weight"] == "1/sqrt(thread_n)")].round(2).to_string(index=False))
main = TONE[TONE["weight"] == "1/sqrt(thread_n)"].pivot(index="ent", columns="period", values=["net", "lo", "hi"])
print("\nWartime net tone ranking (main weight):")
w_ = TONE[(TONE["weight"] == "1/sqrt(thread_n)") & (TONE["period"] == "2022_war")].sort_values("net", ascending=False)
print(w_[["ent", "n", "net", "lo", "hi"]].round(1).to_string(index=False))
print("\nChange 2019 -> 2022 war (pp), all three weights:")
cw = CHG.pivot(index="ent", columns="weight", values="change").round(1)
cm_ = CHG[CHG["weight"] == "1/sqrt(thread_n)"].set_index("ent")[["lo", "hi"]].round(1)
cw = cw.join(cm_.rename(columns={"lo": "lo (main)", "hi": "hi (main)"})).sort_values("1/sqrt(thread_n)")
print(cw.to_string())
same_sign = (np.sign(cw[["none", "1/sqrt(thread_n)", "1/thread_n"]]).nunique(axis=1) == 1)
print(f"\nSign of the change is the same under all three weights for {same_sign.sum()} of {len(cw)} countries; "
      f"different for: {', '.join(cw.index[~same_sign]) or 'none'}")
TONE.to_csv(OUT / "serious_tone_boot.csv", index=False)
CHG.to_csv(OUT / "serious_tone_change.csv", index=False)

# ================================================================================ C. H8
head("C. H8: change in attention vs change in tone across countries")
cnt = FOCUS.groupby(["ent", "per"], observed=True).size().unstack(fill_value=0).reindex(columns=[0, 1, 2], fill_value=0)
cnt.index = cnt.index.astype(str)
RATE = cnt / N_CORE.reindex([0, 1, 2]).to_numpy() * 1000
del FOCUS
D.pop("FOCUS", None)
q = CHG[CHG["weight"] == "1/sqrt(thread_n)"].set_index("ent")[["change"]]
q["att"] = np.log2(RATE[2] / RATE[0]).reindex(q.index)
q = q.replace([np.inf, -np.inf], np.nan).dropna()
q8 = q.drop(index=[e for e in ("Ukraine", "Russia") if e in q.index])
x, y = q8["att"].to_numpy(), q8["change"].to_numpy()
r = np.corrcoef(x, y)[0, 1]
rho = pd.Series(x).rank().corr(pd.Series(y).rank())
bs = [], []
for _ in range(5000):
    i = RNG.integers(0, len(x), len(x))
    if np.std(x[i]) > 0 and np.std(y[i]) > 0:
        bs[0].append(np.corrcoef(x[i], y[i])[0, 1])
        bs[1].append(pd.Series(x[i]).rank().corr(pd.Series(y[i]).rank()))
perm = np.array([np.corrcoef(x, RNG.permutation(y))[0, 1] for _ in range(5000)])
p_perm = (1 + (np.abs(perm) >= abs(r)).sum()) / (len(perm) + 1)
print(f"n = {len(q8)} countries (Ukraine and Russia excluded)")
print(f"Pearson r = {r:.2f}  95% CI [{np.percentile(bs[0], 2.5):.2f}, {np.percentile(bs[0], 97.5):.2f}]  "
      f"permutation p = {p_perm:.3f}")
print(f"Spearman rho = {rho:.2f}  95% CI [{np.percentile(bs[1], 2.5):.2f}, {np.percentile(bs[1], 97.5):.2f}]")
print(f"Countries with less attention (per 1,000) in war than 2019: {(q8['att'] < 0).sum()} of {len(q8)}; "
      f"with warmer tone: {(q8['change'] > 0).sum()} of {len(q8)}")
q8.assign(attention_ratio=2 ** q8["att"]).to_csv(OUT / "serious_h8.csv")
pd.DataFrame([dict(n=len(q8), pearson=r, pearson_lo=np.percentile(bs[0], 2.5), pearson_hi=np.percentile(bs[0], 97.5),
                   p_perm=p_perm, spearman=rho, spearman_lo=np.percentile(bs[1], 2.5),
                   spearman_hi=np.percentile(bs[1], 97.5))]).to_csv(OUT / "serious_h8_summary.csv", index=False)

# ================================================================================ D. H9
head("D. H9: which wartime comments reach the top 10% by score")
cmask = ((R["per"] == 2) & (R["type"] == "comment") & R["core"]).to_numpy()
C = R.loc[cmask, ["sub", "week", "thread", "score", "nw"]]
top_sw = np.zeros(len(R), bool)
top_sw[C.index] = (C.groupby(["sub", "week"], observed=True)["score"].rank(pct=True) >= 0.9).to_numpy()
tsize = C.groupby("thread")["score"].transform("size")
top_th = np.zeros(len(R), bool)
top_th[C.index] = (C.groupby("thread")["score"].rank(pct=True) >= 0.9).to_numpy()
big_thread = np.zeros(len(R), bool)
big_thread[C.index] = (tsize >= 20).to_numpy()
nwq = np.full(len(R), -1, np.int8)
nwq[C.index] = pd.qcut(C["nw"], 5, labels=False, duplicates="drop").to_numpy()
base_sw = top_sw[cmask].mean()
base_th = top_th[cmask & big_thread].mean()
del C, tsize

TR = RC[(RC["per"] == 2) & (RC["type"] == "comment") & RC["ent"].isin(["Ukraine", "Russia"])].copy()
rr = TR["row"].to_numpy()
TR["top_sw"], TR["top_th"], TR["big"], TR["q"] = top_sw[rr], top_th[rr], big_thread[rr], nwq[rr]
TR["nw"] = R["nw"].to_numpy()[rr]
del rr

h9 = []
for label, df, col, base in (("percentile within subreddit-week", TR, "top_sw", base_sw),
                             ("percentile within thread (threads with >=20 comments)", TR[TR["big"]], "top_th", base_th)):
    est, reps = thread_boot(df, ["ent", "v"], col, None, 400, N_THREADS)
    lo, hi = ci(reps)
    n_ = df.groupby(["ent", "v"]).size()
    for (e, v), x_, l_, h_ in zip(est.index, est.to_numpy(), lo, hi):
        neu = reps[(e, 0)].to_numpy()
        ratio = reps[(e, v)].to_numpy() / neu
        h9.append(dict(method=label, ent=e, tone=int(v), n=int(n_[(e, v)]), share_top=x_ * 100, lo=l_ * 100,
                       hi=h_ * 100, ratio_vs_neutral=x_ / est[(e, 0)], ratio_lo=np.percentile(ratio, 2.5),
                       ratio_hi=np.percentile(ratio, 97.5), baseline=base * 100))
H9 = pd.DataFrame(h9)
print(f"Baseline: {base_sw:.1%} of all wartime core comments are in the top 10% of their subreddit-week; "
      f"{base_th:.1%} within their thread.")
print(H9.round(3).to_string(index=False))

print("\nMedian length (words) by tone:")
print(TR.groupby(["ent", "v"])["nw"].median().unstack().to_string())
std_rows = []
for e in ("Ukraine", "Russia"):
    s = TR[(TR["ent"] == e) & (TR["q"] >= 0)]
    tab = s.groupby(["v", "q"])["top_sw"].mean().unstack()
    wq = s[s["v"] == 0]["q"].value_counts(normalize=True).sort_index()
    for v in (-1, 0, 1):
        std = (tab.loc[v].reindex(wq.index) * wq).sum()
        std_rows.append(dict(ent=e, tone=v, raw=s[s["v"] == v]["top_sw"].mean() * 100, length_standardised=std * 100))
STD = pd.DataFrame(std_rows)
STD["ratio_raw"] = STD["raw"] / STD.groupby("ent")["raw"].transform(lambda z: z.iloc[1])
STD["ratio_std"] = STD["length_standardised"] / STD.groupby("ent")["length_standardised"].transform(lambda z: z.iloc[1])
print("\nShare in top 10% (subreddit-week), raw vs standardised to the length mix of neutral comments:")
print(STD.round(2).to_string(index=False))
H9.to_csv(OUT / "serious_h9.csv", index=False)
STD.to_csv(OUT / "serious_h9_length.csv", index=False)
del TR, top_sw, top_th, big_thread, nwq

# ================================================================================ E. tone model
head("E. Tone model: accuracy by country on the gold pairs; misclassification-corrected net tone")
LAB = ["negative", "neutral", "positive"]
gold = pd.read_csv(REACTIONS_DIR / "gold_predictions_ft2.csv")
gold["ok"] = gold["y"] == gold["pred_ft2"]
sgn = {"negative": -1, "neutral": 0, "positive": 1}
by = []
for t, g in gold.groupby("target"):
    if len(g) < 25:
        continue
    k, n = int(g["ok"].sum()), len(g)
    l_, h_ = wilson(k, n)
    by.append(dict(target=t, n=n, accuracy=k / n, lo=l_, hi=h_,
                   true_net=g["y"].map(sgn).mean() * 100, model_net=g["pred_ft2"].map(sgn).mean() * 100))
k, n = int(gold["ok"].sum()), len(gold)
l_, h_ = wilson(k, n)
by.append(dict(target="ALL", n=n, accuracy=k / n, lo=l_, hi=h_, true_net=gold["y"].map(sgn).mean() * 100,
               model_net=gold["pred_ft2"].map(sgn).mean() * 100))
BY = pd.DataFrame(by)
print(BY.round(2).to_string(index=False))
BY.to_csv(OUT / "serious_model_by_country.csv", index=False)


def confusion(g):
    return pd.crosstab(pd.Categorical(g["y"], LAB), pd.Categorical(g["pred_ft2"], LAB), dropna=False).to_numpy().astype(float)


def correct(qv, cm):
    M = cm / cm.sum(axis=1, keepdims=True)              # P(pred | true), rows = true
    p = np.linalg.solve(M.T, qv)
    p = np.clip(p, 0, None)
    return p / p.sum()


shares = net_table(RC[RC["ent"].isin(["Ukraine", "Russia"])], ["ent", "per"])
cm0 = confusion(gold)
boots = [confusion(gold.iloc[RNG.integers(0, len(gold), len(gold))]) for _ in range(2000)]
corr_rows = []
cors = {}
for (e, p), r_ in shares.iterrows():
    qv = r_[["neg_share", "neu_share", "pos_share"]].to_numpy(float)
    pc = correct(qv, cm0)
    bnet = np.array([(lambda z: z[2] - z[0])(correct(qv, b)) for b in boots])
    cors[(e, p)] = bnet
    corr_rows.append(dict(ent=e, period=PER_NAME[p], model_net=(qv[2] - qv[0]) * 100,
                          corrected_net=(pc[2] - pc[0]) * 100,
                          lo=np.percentile(bnet, 2.5) * 100, hi=np.percentile(bnet, 97.5) * 100,
                          corrected_neg=pc[0] * 100, corrected_pos=pc[2] * 100))
for p in (0, 1, 2):
    gap = cors[("Ukraine", p)] - cors[("Russia", p)]
    m_gap = (shares.loc[("Ukraine", p), "net"] - shares.loc[("Russia", p), "net"]) * 100
    corr_rows.append(dict(ent="gap Ukraine-Russia", period=PER_NAME[p], model_net=m_gap,
                          corrected_net=np.median(gap) * 100, lo=np.percentile(gap, 2.5) * 100,
                          hi=np.percentile(gap, 97.5) * 100))
COR = pd.DataFrame(corr_rows)
print("\nNet tone corrected with the pooled gold confusion matrix (CI from resampling the 389 gold pairs):")
print(COR.round(1).to_string(index=False))
COR.to_csv(OUT / "serious_tone_corrected.csv", index=False)

# ================================================================================ F. H4
head("F. H4: share of records in the largest 1% of threads, on equal numbers of threads")
sizes = {p: R[R["per"] == p].groupby("thread").size().to_numpy() for p in (0, 1, 2)}
m = min(len(s) for s in sizes.values())
k = max(1, int(round(m * 0.01)))
h4 = []
for p, s in sizes.items():
    full = np.sort(s)[::-1]
    full_share = full[: max(1, int(round(len(s) * 0.01)))].sum() / full.sum()
    sub = []
    for _ in range(300):
        t = np.sort(RNG.choice(s, m, replace=False))[::-1]
        sub.append(t[:k].sum() / t.sum())
    h4.append(dict(period=PER_NAME[p], threads=len(s), full_top1_share=full_share * 100,
                   equal_n_top1_share=np.mean(sub) * 100, lo=np.percentile(sub, 2.5) * 100,
                   hi=np.percentile(sub, 97.5) * 100, median_thread_size=np.median(s)))
H4 = pd.DataFrame(h4)
print(f"Equal-size comparison: {m:,} threads drawn from each period (300 draws), top {k} threads = 1%.")
print(H4.round(1).to_string(index=False))
H4.to_csv(OUT / "serious_h4.csv", index=False)
print("\nDone.")
