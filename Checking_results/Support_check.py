"""
Checking the military-aid keyword flag (aid_military in Data_parsing/filter_redit.py) by hand.

The HW4 finding "talk of support turned to weapons" rests on this flag, so we check:
  * precision: how many FLAGGED records really discuss military support for Ukraine;
  * missed records: how many UNFLAGGED records discuss it anyway (to estimate recall).

Step 1:  python Checking_results/Support_check.py prepare
         -> Checking_results/Data/support_to_label.csv   (fill `label` with S, W or N)
            Rows are shuffled and do not say what the keywords decided, so labels are blind.
Step 2:  python Checking_results/Support_check.py evaluate [labelled_file.csv]
         -> printed report + Checking_results/Data/support_results.csv

Sample: core records only (no us_domestic / is_lifestyle), the base of the content analysis.
25 flagged + 25 unflagged records per period (150 in total). Overall numbers are weighted by
the number of flagged / unflagged core records in each period.

Labels (column `label`):
  S = military SUPPORT for Ukraine is discussed: sending, promising, asking for, delaying,
      refusing or debating weapons, ammunition, equipment, training, intelligence, a no-fly zone,
      or money earmarked for weapons. Opinions count ("Germany should send tanks", "stop arming
      Ukraine"). In 2019: the US military aid withheld from Ukraine counts as S.
  W = WEAPONS of Ukraine's side are discussed, but not the support itself
      (e.g. "HIMARS hit a depot in Kherson", "Javelins are wrecking Russian tanks").
  N = neither: Russian weapons or ammunition only, battle news without supplied weapons,
      a weapon word used in another sense, unrelated text.
Judge the record together with its thread title. Put doubts in `note` (start it with "borderline").
`evaluate` reports two versions: strict (only S is correct) and broad (S or W is correct).
"""
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "Data_parsing" / "data" / "reddit_ukraine_support.csv"
OUT_DIR = ROOT / "Checking_results" / "Data"
TO_LABEL = OUT_DIR / "support_to_label.csv"
KEY = OUT_DIR / "support_key.csv"
POOLS = OUT_DIR / "support_pools.csv"
RESULTS = OUT_DIR / "support_results.csv"

PERIODS = ["2019", "2022_pre", "2022_war"]
PER_CELL = 25          # per period and per flag value -> 150 records
SEED = 2026
CHUNK = 300_000
FLAG = "aid_military"


def period_of(date):
    d = pd.to_datetime(date, format="%Y-%m-%d")
    return np.where(d.dt.year == 2019, "2019", np.where(d < pd.Timestamp("2022-02-24"), "2022_pre", "2022_war"))


def link(sub, thread_id, rec_id, rec_type):
    if rec_type == "submission":
        return f"https://www.reddit.com/r/{sub}/comments/{rec_id}/"
    return f"https://www.reddit.com/r/{sub}/comments/{thread_id}/_/{rec_id}/"


def is_one(s):
    return s.str.strip().isin(["1", "1.0", "True", "true"])


def prepare():
    if TO_LABEL.exists():
        done = pd.read_csv(TO_LABEL, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        if done["label"].str.strip().ne("").any():
            sys.exit(f"{TO_LABEL.name} already has labels; delete or rename it to draw a new sample")
    rng = np.random.default_rng(SEED)

    # pass 1: random sample of core records per (period, flag) and pool sizes, without the text column
    cols = ["id", "type", "subreddit", "date", "thread_id", "us_domestic", "is_lifestyle", FLAG]
    best, pools = [], {}
    for ch in pd.read_csv(DATASET, usecols=cols, dtype=str, keep_default_na=False, chunksize=CHUNK):
        ch = ch[~is_one(ch["us_domestic"]) & ~is_one(ch["is_lifestyle"])].copy()
        ch["period"] = period_of(ch["date"])
        ch["flag"] = is_one(ch[FLAG]).astype(int)
        for k, n in ch.groupby(["period", "flag"]).size().items():
            pools[k] = pools.get(k, 0) + int(n)
        ch["u"] = rng.random(len(ch))
        best.append(ch.sort_values("u").groupby(["period", "flag"]).head(PER_CELL))
        best = [pd.concat(best).sort_values("u").groupby(["period", "flag"]).head(PER_CELL)]
    s = best[0].copy()

    # pass 2: texts of the sampled records and the titles of their threads
    need = set(s["id"]) | set(s["thread_id"])
    text, title = {}, {}
    for ch in pd.read_csv(DATASET, usecols=["id", "type", "text"], dtype=str, keep_default_na=False,
                          chunksize=CHUNK):
        ch = ch[ch["id"].isin(need)]
        text.update(zip(ch["id"], ch["text"]))
        sub_ = ch[ch["type"] == "submission"]
        title.update(zip(sub_["id"], sub_["text"].str.slice(0, 300)))
    s["text"] = s["id"].map(text)
    s["thread_title"] = [("(this is the post itself)" if t == "submission" else title.get(th, "(thread title not in dataset)"))
                         for t, th in zip(s["type"], s["thread_id"])]
    s["link"] = [link(a, b, c, d) for a, b, c, d in zip(s["subreddit"], s["thread_id"], s["id"], s["type"])]

    s = s.sample(frac=1, random_state=SEED).reset_index(drop=True)
    s["n"] = np.arange(1, len(s) + 1)
    s["label"] = ""
    s["note"] = ""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    s[["n", "period", "subreddit", "type", "link", "thread_title", "text", "label", "note"]].to_csv(
        TO_LABEL, index=False, encoding="utf-8-sig")
    s[["n", "id", "period", "flag"]].to_csv(KEY, index=False, encoding="utf-8-sig")
    p = pd.Series(pools).rename_axis(["period", "flag"]).unstack().reindex(PERIODS)
    p.columns = ["unflagged", "flagged"]
    p.to_csv(POOLS)
    print(f"{len(s)} records -> {TO_LABEL}")
    print(p.to_string())


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def weighted(t):
    """Share across periods weighted by pool size, with a normal-approximation CI."""
    w = t["pool"] / t["pool"].sum()
    share = float((w * t["share"]).sum())
    se = float(np.sqrt((w ** 2 * t["share"] * (1 - t["share"]) / t["labelled"]).sum()))
    if se > 0:
        return share, max(share - 1.96 * se, 0), min(share + 1.96 * se, 1)
    return share, float((w * t["lo"]).sum()), float((w * t["hi"]).sum())


def evaluate(path=TO_LABEL):
    lab = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    key = pd.read_csv(KEY, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    pools = pd.read_csv(POOLS, dtype={"period": str}).set_index("period")
    d = lab.drop(columns=["period"]).merge(key, on="n")
    d["label"] = d["label"].str.strip().str.upper()
    done = d[d["label"].isin(["S", "W", "N"])].copy()
    done["flag"] = done["flag"].astype(int)
    print(f"Labelled: {len(done)} of {len(d)} records "
          f"({(done['flag'] == 1).sum()} flagged, {(done['flag'] == 0).sum()} unflagged)")
    print("Labels:", done["label"].value_counts().to_dict(), "\n")

    rows = []
    for version, positive in (("strict (S)", {"S"}), ("broad (S or W)", {"S", "W"})):
        done["y"] = done["label"].isin(positive).astype(int)
        for flag, name, pool_col in ((1, "precision", "flagged"), (0, "missed share", "unflagged")):
            t = []
            for p in PERIODS:
                x = done[(done["flag"] == flag) & (done["period"] == p)]
                k, n = int(x["y"].sum()), len(x)
                lo, hi = wilson(k, n)
                t.append(dict(version=version, measure=name, period=p, labelled=n, positive=k,
                              share=k / n if n else np.nan, lo=lo, hi=hi, pool=int(pools.loc[p, pool_col])))
            t = pd.DataFrame(t)
            t = t[t["labelled"] > 0]
            sh, lo, hi = weighted(t)
            rows += t.to_dict("records")
            rows.append(dict(version=version, measure=name, period="all (weighted)", labelled=int(t["labelled"].sum()),
                             positive=int(t["positive"].sum()), share=sh, lo=lo, hi=hi, pool=int(t["pool"].sum())))
    r = pd.DataFrame(rows)

    # recall, F1 and the estimated confusion matrix over the whole analysis base (weighted)
    extra = []
    for version in r["version"].unique():
        a = r[(r["version"] == version) & (r["period"] == "all (weighted)")].set_index("measure")
        P, M = a.loc["precision"], a.loc["missed share"]
        tp, fp = P["share"] * P["pool"], (1 - P["share"]) * P["pool"]
        fn, tn = M["share"] * M["pool"], (1 - M["share"]) * M["pool"]
        recall = tp / (tp + fn)
        recall_low = P["lo"] * P["pool"] / (P["lo"] * P["pool"] + M["hi"] * M["pool"])
        f1 = 2 * P["share"] * recall / (P["share"] + recall)
        extra.append(dict(version=version, measure="recall", period="all (weighted)", share=recall, lo=recall_low))
        extra.append(dict(version=version, measure="F1", period="all (weighted)", share=f1))
        print(f"=== {version}")
        for _, x in r[(r["version"] == version)].iterrows():
            print(f"  {x['measure']:>12} {x['period']:>15}: {x['share']:.0%} (95% CI {x['lo']:.0%}–{x['hi']:.0%}), "
                  f"{x['positive']}/{x['labelled']}")
        print(f"  {'recall':>12} {'all (weighted)':>15}: {recall:.0%} (at least {recall_low:.0%})")
        print(f"  {'F1':>12} {'all (weighted)':>15}: {f1:.2f}")
        cm = pd.DataFrame([[tp, fn], [fp, tn]], index=["truly support", "not support"],
                          columns=["flagged", "not flagged"])
        print("  Estimated confusion matrix over all core records (thousands):")
        print(textwrap.indent((cm / 1000).round(0).astype(int).to_string(), "    "), "\n")
    # precision-corrected share of core records: flagged share x precision (a lower bound, since misses are ignored)
    print("=== Precision-corrected share of core records (flagged share x precision; lower bound)")
    for version in r["version"].unique():
        for p in PERIODS:
            x = r[(r["version"] == version) & (r["measure"] == "precision") & (r["period"] == p)].iloc[0]
            flagged_share = pools.loc[p, "flagged"] / pools.loc[p, ["flagged", "unflagged"]].sum()
            extra.append(dict(version=version, measure="corrected share", period=p, share=flagged_share * x["share"],
                              lo=flagged_share * x["lo"], hi=flagged_share * x["hi"]))
            print(f"  {version:>15} {p:>9}: flagged {flagged_share:.2%} x precision {x['share']:.0%} = "
                  f"{flagged_share * x['share']:.2%} (95% CI {flagged_share * x['lo']:.2%}–{flagged_share * x['hi']:.2%})")
    print()
    r = pd.concat([r, pd.DataFrame(extra)], ignore_index=True)
    r.to_csv(RESULTS, index=False)

    done["y"] = (done["label"] == "S").astype(int)
    for title, sub in (("Flagged but not support (false positives, strict)", done[(done["flag"] == 1) & (done["y"] == 0)]),
                       ("Not flagged but support (missed)", done[(done["flag"] == 0) & (done["y"] == 1)])):
        print(f"{title} ({len(sub)}):")
        for _, x in sub.iterrows():
            print(f"  [{x['n']}] {x['period']} r/{x['subreddit']} label={x['label']} {x['note']}\n      {x['text'][:220]}")
        if not len(sub):
            print("  none")
        print()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "prepare":
        prepare()
    elif mode == "evaluate":
        evaluate(Path(sys.argv[2]) if len(sys.argv) > 2 else TO_LABEL)
    else:
        print(__doc__)
