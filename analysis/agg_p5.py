"""Aggregate P5 (group-clustered deletion / exact ALS unlearning).

Input: results/p5/<ds>_<model>....jsonl, one record per (selection, fraction, rep),
plus 'seednoise' records (original data, another init seed).
For each dataset x model x selection x fraction (reps = independent deletion draws):
  d_<metric>      retrain minus original, on the remaining users
  churn_<group>   1 - top-10 Jaccard(original, retrain) by user group
  warm<j>_gap     1 - top-10 Jaccard(warm-j, retrain): how far approximate unlearning is
                  from exact unlearning
  warm<j>_dUGF    UGF(warm-j) - UGF(retrain)
  expl_changed    share of sampled remaining users whose exact explanation changes
                  (Jaccard of deletion sets < 1), expl_flip: validity flips
Reference: the same quantities for seed noise.
Tests (reps as units): each clustered selection vs random selection at the same
fraction (Welch t), and within-run group gap in churn (paired t over reps).
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
DM = ["NDCG@10", "NDCG_active", "NDCG_inactive", "UGF", "UGF_gender", "APLT", "Coverage", "Gini"]
CH = ["churn_all", "churn_active", "churn_inactive", "churn_gender0", "churn_gender1"]


def expl_stats(ex):
    if not ex:
        return {}
    j = np.array([e["jaccard"] for e in ex if e.get("jaccard") is not None], float)
    # e1 exists only when the target is still in the retrained top-N
    flip = np.array([e["e0_valid"] != e["e1_valid"] for e in ex if "e1_valid" in e])
    moved = np.array([e.get("t_rank_after", 0) > 0 for e in ex])
    dropped = np.array(["e1_valid" not in e for e in ex])
    return {"expl_changed": float(np.mean(j < 1)) if len(j) else np.nan,
            "expl_jaccard": float(np.mean(j)) if len(j) else np.nan,
            "expl_flip": float(flip.mean()) if len(flip) else np.nan,
            "target_moved": float(moved.mean()), "target_dropped": float(dropped.mean()), "n_expl": len(ex)}


def load(tag="p5"):
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, "results", tag, "*.jsonl"))):
        stem = os.path.basename(f)[:-6]
        ds, model = stem.split("_")[:2]
        for line in open(f):
            r = json.loads(line)
            base = {"dataset": ds, "model": model, "rep": r["rep"]}
            if r.get("method") == "seednoise":
                m = r["metrics"]
                rows.append({**base, "selection": "seed noise", "fraction": 0.0,
                             **{c: m.get(c, np.nan) for c in CH}, **expl_stats(r.get("expl"))})
                continue
            c = r["conditions"]
            o, t = c["original"], c["retrain"]
            row = {**base, "selection": r["selection"], "fraction": r["fraction"], "n_deleted": r["n_deleted"],
                   "deleted_active_share": r["deleted_active_share"],
                   "deleted_train_share": r["deleted_train_share"]}
            row.update({f"d_{m}": t.get(m, np.nan) - o.get(m, np.nan) for m in DM})
            row.update({m: t.get(m, np.nan) for m in CH})
            for w in ("warm1", "warm3"):
                if w in c:
                    row[f"{w}_gap"] = 1 - c[w].get("jaccard_to_retrain", np.nan)
                    row[f"{w}_dUGF"] = c[w]["UGF"] - t["UGF"]
                    row[f"{w}_dNDCG"] = c[w]["NDCG@10"] - t["NDCG@10"]
            row.update(expl_stats(r.get("expl")))
            rows.append(row)
    return pd.DataFrame(rows)


def main(tag="p5"):
    os.makedirs(OUT, exist_ok=True)
    df = load(tag)
    df.to_csv(os.path.join(OUT, f"{tag}_raw.csv"), index=False)
    num = [c for c in df.columns if c not in ("dataset", "model", "selection", "fraction", "rep")]
    summ = df.groupby(["dataset", "model", "selection", "fraction"])[num].agg(["mean", "std", "count"])
    summ.to_csv(os.path.join(OUT, f"{tag}_summary.csv"))
    tests = []
    for (ds, mdl, fr), d in df[df.selection != "seed noise"].groupby(["dataset", "model", "fraction"]):
        rnd = d[d.selection == "random"]
        for sel in d.selection.unique():
            if sel == "random":
                continue
            x = d[d.selection == sel]
            for met in ["churn_all", "d_UGF", "d_UGF_gender", "d_NDCG@10", "expl_changed"]:
                a, b = x[met].dropna(), rnd[met].dropna()
                if len(a) >= 2 and len(b) >= 2:
                    tt = stats.ttest_ind(a, b, equal_var=False)
                    tests.append({"dataset": ds, "model": mdl, "fraction": fr, "test": f"{sel} vs random",
                                  "metric": met, "mean_a": a.mean(), "mean_b": b.mean(),
                                  "diff": a.mean() - b.mean(), "p": tt.pvalue, "n_a": len(a), "n_b": len(b)})
        for sel in d.selection.unique():
            x = d[d.selection == sel]
            for g0, g1 in [("churn_active", "churn_inactive"), ("churn_gender0", "churn_gender1")]:
                dd = (x[g0] - x[g1]).dropna()
                if len(dd) >= 2 and dd.std(ddof=1) > 0:
                    tests.append({"dataset": ds, "model": mdl, "fraction": fr, "test": f"{sel}: {g0} - {g1}",
                                  "metric": "churn gap", "mean_a": x[g0].mean(), "mean_b": x[g1].mean(),
                                  "diff": dd.mean(), "p": stats.ttest_1samp(dd, 0).pvalue, "n_a": len(dd),
                                  "n_b": len(dd)})
    T = pd.DataFrame(tests)
    T.to_csv(os.path.join(OUT, f"{tag}_tests.csv"), index=False)
    pd.set_option("display.width", 250)
    show = ["churn_all", "churn_active", "churn_inactive", "churn_gender0", "churn_gender1", "d_NDCG@10", "d_UGF",
            "d_UGF_gender", "warm1_gap", "warm3_gap", "expl_changed", "expl_flip"]
    show = [c for c in show if c in df.columns]
    print(df.groupby(["dataset", "model", "selection", "fraction"])[show].mean().round(4).to_string())
    if len(T):
        print(T.round(4).to_string())


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
