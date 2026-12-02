"""
Checking the relevance filter (Data_parsing/filter_redit.py) by hand.

Two questions:
  * precision: how many records KEPT by the filter are really about our topic
    (e.g. "Poland beat Ukraine" in football should not be there);
  * missed records: how many records DROPPED by the filter were in fact relevant.

Step 1:  python Checking_results/Relevance_check.py prepare
         -> Checking_results/Data/relevance_to_label.csv   (open it and fill `is_relevant` with 1 or 0)
            Rows are shuffled and do not say whether the filter kept or dropped them,
            so the labels are not influenced by the filter's decision.
Step 2:  python Checking_results/Relevance_check.py evaluate
         -> printed report + Checking_results/Data/relevance_results.csv

Where the records come from
  * kept:    a new random sample from the final dataset (reddit_ukraine_support.csv);
  * dropped: the raw Reddit dumps are no longer on disk, so we use the "dropped" part of
             Data_parsing/data/validation_sample.csv (written by an earlier run of the filter)
             and keep only the records that are NOT in the final dataset, i.e. the ones the final
             filter also drops.
Both samples are stratified by period; overall numbers are weighted by the size of each period
(pool sizes come from the subreddit_day_total denominators of the final dataset).
Limitations of the dropped sample: it cannot contain records that the earlier filter kept but the
final one drops (a small group), and with ~33 records per period its intervals are wide.
The "analysis base" precision is weighted by the size of all kept records, not of core records only.

What counts as relevant (is_relevant = 1): the record is about Ukraine, the Russia–Ukraine
conflict or war, Russia's aggression, or support for Ukraine (in 2019 also Crimea, Donbas and
Ukrainian politics). Judge a comment together with its thread (open the link when unsure):
a reply in a war thread that reacts to the war counts as relevant. Not relevant (0): sport,
travel, recipes, unrelated politics, a mention of Ukraine only in passing, and replies with no
content of their own ("Can't it be both?", "Link?") even in a war thread.

Doubtful labels: start the note with "ctx" (relevant only through the thread) or "borderline".
`evaluate` then also prints a sensitivity check with all doubtful labels set to 0 and to 1.

Labels in this repository: an AI model (Claude) first proposed a label for all 201 records, blind to
the filter's decision; the 47 doubtful ones were decided with the thread title as context, and the
note of each says which thread and why. The first author then reviewed all 201 labels by hand
(December 2026). Running `prepare` again would overwrite the labels, so it refuses when labels exist.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "Data_parsing" / "data" / "reddit_ukraine_support.csv"
OLD_SAMPLE = ROOT / "Data_parsing" / "data" / "validation_sample.csv"
OUT_DIR = ROOT / "Checking_results" / "Data"
TO_LABEL = OUT_DIR / "relevance_to_label.csv"
KEY = OUT_DIR / "relevance_key.csv"
POOLS = OUT_DIR / "relevance_pools.csv"
RESULTS = OUT_DIR / "relevance_results.csv"

PERIODS = ["2019", "2022_pre", "2022_war"]
KEPT_PER_PERIOD = 34          # 102 kept records
DROPPED_PER_PERIOD = 33       # 99 dropped records
SEED = 12
CHUNK = 200_000


def period_of(date):
    d = pd.to_datetime(date, format="%Y-%m-%d")
    return np.where(d.dt.year == 2019, "2019", np.where(d < pd.Timestamp("2022-02-24"), "2022_pre", "2022_war"))


def link(sub, thread_id, rec_id, rec_type):
    if rec_type == "submission":
        return f"https://www.reddit.com/r/{sub}/comments/{rec_id}/"
    return f"https://www.reddit.com/r/{sub}/comments/{thread_id}/_/{rec_id}/"


def prepare():
    if TO_LABEL.exists():
        done = pd.read_csv(TO_LABEL, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        if done["is_relevant"].str.strip().ne("").any():
            sys.exit(f"{TO_LABEL.name} already has labels; delete or rename it to draw a new sample")
    rng = np.random.default_rng(SEED)
    old = pd.read_csv(OLD_SAMPLE, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    old_ids = set(old["id"])

    # one pass over the final dataset: random kept sample, pool sizes, and which old ids are still kept
    cols = ["id", "type", "subreddit", "date", "thread_id", "text", "topic_source", "us_domestic",
            "is_lifestyle", "subreddit_day_total"]
    best, kept_n, day_tot, in_final = [], {p: 0 for p in PERIODS}, {}, set()
    for ch in pd.read_csv(DATASET, usecols=cols, dtype=str, keep_default_na=False, chunksize=CHUNK):
        ch["period"] = period_of(ch["date"])
        for p, n in ch["period"].value_counts().items():
            kept_n[p] += int(n)
        for k, v in ch.drop_duplicates(["subreddit", "date", "type"]).set_index(
                ["subreddit", "date", "type"])["subreddit_day_total"].items():
            day_tot[k] = int(float(v or 0))
        in_final.update(ch.loc[ch["id"].isin(old_ids), "id"])
        ch["u"] = rng.random(len(ch))
        best.append(ch.sort_values("u").groupby("period").head(KEPT_PER_PERIOD))
        best = [pd.concat(best).sort_values("u").groupby("period").head(KEPT_PER_PERIOD)]
    kept = best[0].copy()
    kept["sample"] = "kept"
    kept["link"] = [link(s, t, i, ty) for s, t, i, ty in zip(kept["subreddit"], kept["thread_id"],
                                                               kept["id"], kept["type"])]

    # all valid texts per period (denominators), so dropped = valid - kept
    tot = pd.Series(day_tot)
    tot.index = tot.index.set_names(["subreddit", "date", "type"])
    tot = tot.reset_index(name="n")
    tot["period"] = period_of(tot["date"])
    pools = pd.DataFrame({"kept": pd.Series(kept_n), "valid": tot.groupby("period")["n"].sum()}).reindex(PERIODS)
    pools["dropped"] = pools["valid"] - pools["kept"]
    pools.index.name = "period"
    pools.to_csv(POOLS)

    dropped = old[(old["sample"] == "dropped") & ~old["id"].isin(in_final)].copy()
    dropped = (dropped.assign(u=rng.random(len(dropped))).sort_values("u")
               .groupby("period").head(DROPPED_PER_PERIOD))
    # same link format as for kept records, so the link does not reveal which sample a row is from
    thread = dropped["permalink"].str.extract(r"/comments/([a-z0-9]+)", expand=False).fillna("")
    dropped["link"] = [link(s, t, i, ty) for s, t, i, ty in zip(dropped["subreddit"], thread,
                                                                  dropped["id"], dropped["type"])]
    for c in ("us_domestic", "is_lifestyle"):
        dropped[c] = ""

    both = pd.concat([kept, dropped], ignore_index=True)
    both = both.sample(frac=1, random_state=SEED).reset_index(drop=True)
    both["n"] = np.arange(1, len(both) + 1)
    both["is_relevant"] = ""
    both["note"] = ""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    both[["n", "period", "subreddit", "type", "link", "text", "is_relevant", "note"]].to_csv(
        TO_LABEL, index=False, encoding="utf-8-sig")
    both[["n", "id", "sample", "period", "topic_source", "us_domestic", "is_lifestyle"]].to_csv(
        KEY, index=False, encoding="utf-8-sig")
    print(f"{len(kept)} kept + {len(dropped)} dropped records -> {TO_LABEL}")
    print(f"Old validation sample: {len(old_ids & in_final)} of {len(old_ids)} ids are in the final dataset")
    print(pools.to_string())


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def evaluate():
    lab = pd.read_csv(TO_LABEL, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    key = pd.read_csv(KEY, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    pools = pd.read_csv(POOLS, dtype={"period": str}).set_index("period")
    d = lab.drop(columns=["period"]).merge(key, on="n")
    d["y"] = pd.to_numeric(d["is_relevant"].str.strip(), errors="coerce")
    done = d[d["y"].isin([0, 1])]
    print(f"Labelled: {len(done)} of {len(d)} records "
          f"({(done['sample'] == 'kept').sum()} kept, {(done['sample'] == 'dropped').sum()} dropped)\n")

    def table(sub, name, pool_col):
        """Share of relevant records per period and overall (weighted by the size of each period)."""
        rows = []
        for p in PERIODS:
            s = sub[sub["period"] == p]
            k, n = int(s["y"].sum()), len(s)
            lo, hi = wilson(k, n)
            rows.append(dict(sample=name, period=p, labelled=n, relevant=k, share_relevant=k / n if n else np.nan,
                             ci_low=lo, ci_high=hi, pool=int(pools.loc[p, pool_col])))
        t = pd.DataFrame(rows)
        t = t[t["labelled"] > 0]
        w = t["pool"] / t["pool"].sum()
        share = float((w * t["share_relevant"]).sum())
        se = float(np.sqrt((w ** 2 * t["share_relevant"] * (1 - t["share_relevant"]) / t["labelled"]).sum()))
        if se > 0:
            lo, hi = max(share - 1.96 * se, 0), min(share + 1.96 * se, 1)
        else:   # all 0 or all 1: the normal interval collapses, use the weighted Wilson bounds instead
            lo, hi = float((w * t["ci_low"]).sum()), float((w * t["ci_high"]).sum())
        t = pd.concat([t, pd.DataFrame([dict(sample=name, period="all (weighted)", labelled=int(t["labelled"].sum()),
                                             relevant=int(t["relevant"].sum()), share_relevant=share,
                                             ci_low=lo, ci_high=hi, pool=int(t["pool"].sum()))])],
                      ignore_index=True)
        t["est_relevant_in_pool"] = t["share_relevant"] * t["pool"]
        t["est_low"], t["est_high"] = t["ci_low"] * t["pool"], t["ci_high"] * t["pool"]
        return t

    kept = done[done["sample"] == "kept"]
    core = kept[(kept["us_domestic"] != "1") & (kept["is_lifestyle"] != "1")]
    r = pd.concat([table(kept, "kept", "kept"),
                   table(core, "kept, analysis base", "kept"),
                   table(done[done["sample"] == "dropped"], "dropped", "dropped")], ignore_index=True)
    r.to_csv(RESULTS, index=False)

    def show(name, title, fmt):
        print(title)
        for _, x in r[r["sample"] == name].iterrows():
            extra = (f"; ≈ {x['est_relevant_in_pool']:,.0f} (up to {x['est_high']:,.0f}) of {x['pool']:,} records"
                     if name == "dropped" else "")
            print(f"  {x['period']:>15}: {x['share_relevant']:{fmt}} (95% CI {x['ci_low']:{fmt}}–{x['ci_high']:{fmt}}), "
                  f"{x['relevant']}/{x['labelled']}{extra}")

    show("kept", "Precision = share of KEPT records that are relevant", ".0%")
    show("kept, analysis base", "\nPrecision on the analysis base (without us_domestic / is_lifestyle records)", ".0%")
    show("dropped", "\nShare of DROPPED records that are relevant (missed by the filter)", ".1%")

    k_all = r[(r["sample"] == "kept") & (r["period"] == "all (weighted)")].iloc[0]
    d_all = r[(r["sample"] == "dropped") & (r["period"] == "all (weighted)")].iloc[0]
    rel_kept = k_all["est_relevant_in_pool"]
    print(f"\nRecall (share of all relevant records that the filter keeps): "
          f"{rel_kept / (rel_kept + d_all['est_relevant_in_pool']):.0%} as estimated; "
          f"at least {rel_kept / (rel_kept + d_all['est_high']):.0%} with the upper CI bound for missed records")

    # sensitivity: doubtful labels (note starts with "ctx" or "borderline") set all to 0, then all to 1
    doubt = done["note"].str.lower().str.startswith(("ctx", "borderline"))
    if doubt.any():
        print(f"\nSensitivity: {int(doubt.sum())} doubtful labels "
              f"({int((doubt & (done['sample'] == 'kept')).sum())} kept, "
              f"{int((doubt & (done['sample'] == 'dropped')).sum())} dropped)")
        for name, value in (("strict, doubtful = 0", 0), ("lenient, doubtful = 1", 1)):
            alt = done.assign(y=done["y"].where(~doubt, value))
            tk = table(alt[alt["sample"] == "kept"], "kept", "kept").iloc[-1]
            td = table(alt[alt["sample"] == "dropped"], "dropped", "dropped").iloc[-1]
            rk, rd = tk["est_relevant_in_pool"], td["est_relevant_in_pool"]
            print(f"  {name:>22}: precision {tk['share_relevant']:.0%} (CI {tk['ci_low']:.0%}–{tk['ci_high']:.0%}); "
                  f"relevant among dropped {td['share_relevant']:.1%}; recall {rk / (rk + rd):.0%}")

    for title, sub in (("Kept but not relevant", kept[kept["y"] == 0]),
                       ("Dropped but relevant", done[(done["sample"] == "dropped") & (done["y"] == 1)])):
        print(f"\n{title} ({len(sub)}):")
        for _, x in sub.iterrows():
            print(f"  [{x['n']}] {x['period']} r/{x['subreddit']} ({x['topic_source'] or '-'}) "
                  f"{x['note'] or ''}\n      {x['text'][:200]}")
        if not len(sub):
            print("  none")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "prepare":
        prepare()
    elif mode == "evaluate":
        evaluate()
    else:
        print(__doc__)
