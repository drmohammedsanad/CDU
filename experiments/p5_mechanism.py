"""P5 mechanism check: do remaining users who resemble the deleted users change most?

For each deletion condition (same draws as p5_unlearning.py, rep 0..reps-1), retrain
exactly and record, for every evaluated remaining user u,
  churn_u      1 - Jaccard(top-10 before, top-10 after)
  align_u      cosine between u's original factor p_u and the mean original factor
               of the deleted users
  act_u        number of training interactions (activity)
  half_u       churn predicted by Proposition 1: top-10 under the ORIGINAL user
               factors and the item factors after one exact item half-step on the
               remaining data (the first half of a warm-start sweep)
Summary per condition: Spearman(align, churn), Spearman(align, churn) after
removing the rank-linear effect of activity (partial Spearman), and churn by
alignment quintile.

Also: Spearman(half, churn) per user, and the in-group minus out-group contrast of
half-step churn next to that of exact churn.

Output: results/p5/mechanism_<ds>_<model>.jsonl, one record per condition.
"""
import argparse
import copy
import json
import os

import numpy as np
from scipy import stats

from rsbench import config as C
from rsbench.data import load_split
from rsbench.metrics import eval_users, topk_from_score_matrix
from experiments.p5_unlearning import build, reduced


def partial_spearman(x, y, z):
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    res = lambda a, b: a - np.polyval(np.polyfit(b, a, 1), b)  # noqa: E731
    return stats.pearsonr(res(rx, rz), res(ry, rz))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ml1m")
    ap.add_argument("--model", default="iALS")
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--lam", type=float, default=100.0)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--fractions", default="0.1")
    ap.add_argument("--selections", default="random,active,inactive,gender0,gender1")
    ap.add_argument("--reps", type=int, default=2)
    a = ap.parse_args()
    hp = dict(k=a.k, lam=a.lam, alpha=a.alpha, iters=a.iters)
    out = os.path.join(C.RESULTS, "p5", f"mechanism_{a.dataset}_{a.model}.jsonl")
    done = {json.loads(l)["key"] for l in open(out)} if os.path.exists(out) else set()
    fout = open(out, "a")

    sp = load_split(a.dataset, 0)
    all_test = eval_users(sp, sp.test, None)
    orig = build(a.model, hp, 0).fit(sp)
    mu = getattr(orig, "mu", None)
    P0 = orig.P / np.maximum(np.linalg.norm(orig.P, axis=1, keepdims=True), 1e-12)
    act = np.bincount(sp.train[:, 0].astype(int), minlength=sp.n_users)
    pools = {"random": np.arange(sp.n_users), "inactive": np.where(sp.user_group == 0)[0],
             "active": np.where(sp.user_group == 1)[0]}
    for gname, garr in sp.extra_user_groups.items():
        pools[f"{gname}0"] = np.where(garr == 0)[0]
        pools[f"{gname}1"] = np.where(garr == 1)[0]
    for frac in map(float, a.fractions.split(",")):
        n_del = int(round(frac * sp.n_users))
        for sel in a.selections.split(","):
            pool = pools.get(sel)
            if pool is None or len(pool) < n_del:
                continue
            for rep in range(a.reps):
                key = f"{sel}|{frac}|{rep}"
                if key in done:
                    continue
                rng = np.random.default_rng(10_000 + 97 * rep + int(frac * 1000))  # same draws as p5_unlearning
                deleted = np.sort(rng.choice(pool, n_del, replace=False))
                rem = np.setdiff1d(all_test, deleted)
                if len(rem) > C.MAX_TEST_USERS:
                    rem = np.sort(np.random.default_rng(rep).choice(rem, C.MAX_TEST_USERS, replace=False))
                top0 = topk_from_score_matrix(orig.score_users, sp, rem)
                kw = {"mu": mu} if a.model == "ALS" else {}
                retr = build(a.model, hp, 0).fit(reduced(sp, deleted), **kw)
                top1 = topk_from_score_matrix(retr.score_users, sp, rem)
                churn = np.array([1 - len(set(x) & set(y)) / len(set(x) | set(y)) for x, y in zip(top0, top1)])
                init = (orig.P, orig.Q, orig.bu, orig.bi) if a.model == "ALS" else (orig.P, orig.Q)
                w1 = build(a.model, dict(hp, iters=1), 0).fit(reduced(sp, deleted), init=init, **kw)
                half = copy.copy(orig)
                half.Q = w1.Q
                if a.model == "ALS":
                    half.bi = w1.bi
                toph = topk_from_score_matrix(half.score_users, sp, rem)
                hchurn = np.array([1 - len(set(x) & set(y)) / len(set(x) | set(y)) for x, y in zip(top0, toph)])
                rho_h, p_h = stats.spearmanr(hchurn, churn)
                grp = None
                if sel in ("active", "inactive"):
                    grp = sp.user_group[rem] == (1 if sel == "active" else 0)
                elif sel[:-1] in sp.extra_user_groups:
                    grp = sp.extra_user_groups[sel[:-1]][rem] == int(sel[-1])
                contrast = lambda v: float(v[grp].mean() - v[~grp].mean()) if grp is not None else None  # noqa: E731
                c = orig.P[deleted].mean(0)
                align = P0[rem] @ (c / np.linalg.norm(c))
                rho, p = stats.spearmanr(align, churn)
                prho, pp = partial_spearman(align, churn, act[rem])
                q = np.quantile(align, [0.2, 0.4, 0.6, 0.8])
                bins = np.digitize(align, q)
                rec = {"key": key, "dataset": a.dataset, "model": a.model, "selection": sel, "fraction": frac,
                       "rep": rep, "n_users": int(len(rem)), "spearman": float(rho), "p": float(p),
                       "partial_spearman_activity": float(prho), "partial_p": float(pp),
                       "churn_by_align_quintile": [float(churn[bins == b].mean()) for b in range(5)],
                       "churn_mean": float(churn.mean()), "half_churn_mean": float(hchurn.mean()),
                       "spearman_half_exact": float(rho_h), "p_half_exact": float(p_h),
                       "inout_exact": contrast(churn), "inout_half": contrast(hchurn)}
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                print(key, "align", round(rho, 3), round(prho, 3), "half~exact", round(rho_h, 3),
                      "inout exact/half", rec["inout_exact"], rec["inout_half"], flush=True)


if __name__ == "__main__":
    main()
