"""P5 (Information Sciences): what does forgetting a group of users do to
everyone else?

For a deletion set D (users who ask to be forgotten), selected either at random
or clustered in one user group, compare for the *remaining* test users:
  original  model trained on all data (what the users had before)
  retrain   exact unlearning: retrain from scratch without D (same init seed)
  warm-j    approximate unlearning: start from the original factors, run j ALS
            sweeps on the reduced data (j = 1, 3)
and a seed-noise reference: the original data retrained with another seed, so
that a deletion effect can be read against ordinary training noise.

Per condition we report accuracy and fairness for remaining users (NDCG@10 by
activity group, UGF, APLT, Coverage, Gini, gender UGF where available), top-10
churn against the original model by group, and, for a sample of remaining
users, how often their exact counterfactual explanation changes.

Output: results/p5/<ds>_<model>.jsonl, one record per (selection, fraction, rep).
"""
import argparse
import copy
import json
import os
import time

import numpy as np

from rsbench import config as C
from rsbench.als import BiasedALS, ImplicitALS
from rsbench.cf import explain
from rsbench.data import load_split
from rsbench.metrics import eval_users, ranking_metrics, topk_from_score_matrix


def build(model, hp, seed):
    if model == "ALS":
        return BiasedALS(k=hp["k"], lam=hp["lam"], iters=hp["iters"], seed=seed)
    return ImplicitALS(k=hp["k"], lam=hp["lam"], alpha=hp["alpha"], iters=hp["iters"], seed=seed)


def reduced(split, deleted):
    s = copy.copy(split)
    keep = ~np.isin(split.train[:, 0].astype(int), deleted)
    s.train = split.train[keep]
    for attr in ("_tcsr",):
        if hasattr(s, attr):
            delattr(s, attr)
    return s


def evaluate(m, split, users, ref_top=None):
    top = topk_from_score_matrix(m.score_users, split, users)
    r = ranking_metrics(top, users, split, split.test)
    out = {k: v for k, v in r.items() if not k.startswith("_")}
    if ref_top is not None:
        jac = np.array([len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in zip(top, ref_top)])
        g = split.user_group[users]
        out["churn_all"] = float(1 - jac.mean())
        out["churn_active"] = float(1 - jac[g == 1].mean())
        out["churn_inactive"] = float(1 - jac[g == 0].mean())
        for gname, garr in split.extra_user_groups.items():
            gg = garr[users]
            out[f"churn_{gname}1"] = float(1 - jac[gg == 1].mean())
            out[f"churn_{gname}0"] = float(1 - jac[gg == 0].mean())
    return out, top


def expl_change(m0, m1, users, N=10, budget=20):
    """For each user: target = m0's top-1; is it still top-N in m1, and how much
    does the exact explanation change (Jaccard of deletion sets)?"""
    rows = []
    for u in users:
        items, ratings = m0.profile(int(u))
        if len(items) < 3:
            continue
        seen = list(map(int, items))
        s = m0.rank_scores(m0.P[u]); s[seen] = -np.inf
        t = int(np.argmax(s))
        s1 = m1.rank_scores(m1.P[u]); s1[seen] = -np.inf
        r1 = int(np.sum(s1 > s1[t]))
        e0 = explain(m0, items, ratings, t, N, budget=budget)
        rec = {"user": int(u), "t_rank_after": r1, "e0_valid": e0["valid"]}
        if r1 < N:
            e1 = explain(m1, items, ratings, t, N, budget=budget)
            A, B = set(e0["removed"]), set(e1["removed"])
            rec.update(e1_valid=e1["valid"],
                       jaccard=len(A & B) / max(1, len(A | B)))
        rows.append(rec)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ml1m")
    ap.add_argument("--model", default="ALS")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--lam", type=float, default=10.0)
    ap.add_argument("--alpha", type=float, default=5.0)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--fractions", default="0.05,0.1,0.2")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--expl_users", type=int, default=150)
    ap.add_argument("--tag", default="p5")
    a = ap.parse_args()
    hp = dict(k=a.k, lam=a.lam, alpha=a.alpha, iters=a.iters)
    out_dir = os.path.join(C.RESULTS, a.tag)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{a.dataset}_{a.model}_k{a.k}_l{a.lam:g}.jsonl")
    done = set()
    if os.path.exists(path):
        done = {json.loads(l)["key"] for l in open(path)}
    fout = open(path, "a")

    sp = load_split(a.dataset, 0)
    all_test = eval_users(sp, sp.test, None)
    orig = build(a.model, hp, 0).fit(sp)
    mu = getattr(orig, "mu", None)
    selections = {"random": np.arange(sp.n_users),
                  "inactive": np.where(sp.user_group == 0)[0],
                  "active": np.where(sp.user_group == 1)[0]}
    for gname, garr in sp.extra_user_groups.items():
        selections[f"{gname}0"] = np.where(garr == 0)[0]
        selections[f"{gname}1"] = np.where(garr == 1)[0]

    # seed-noise reference (no deletion, different init seed)
    for rs in range(1, 3):
        key = f"seednoise|s{rs}"
        if key in done:
            continue
        m = build(a.model, hp, rs).fit(sp)
        users = all_test if len(all_test) <= C.MAX_TEST_USERS else \
            np.sort(np.random.default_rng(0).choice(all_test, C.MAX_TEST_USERS, replace=False))
        _, ref_top = evaluate(orig, sp, users)
        r, _ = evaluate(m, sp, users, ref_top)
        ex_users = np.random.default_rng(7).choice(users, min(a.expl_users, len(users)), replace=False)
        ex = expl_change(orig, m, ex_users)
        fout.write(json.dumps({"key": key, "selection": "none", "fraction": 0.0, "rep": rs,
                               "method": "seednoise", "metrics": r, "expl": ex}) + "\n")
        fout.flush()
        print(key, {k: round(v, 4) for k, v in r.items() if isinstance(v, float)}, flush=True)

    for frac in map(float, a.fractions.split(",")):
        n_del = int(round(frac * sp.n_users))
        for sel, pool in selections.items():
            if len(pool) < n_del:
                continue
            for rep in range(a.reps):
                key = f"{sel}|{frac}|{rep}"
                if key in done:
                    continue
                t0 = time.time()
                rng = np.random.default_rng(10_000 + 97 * rep + int(frac * 1000))
                deleted = np.sort(rng.choice(pool, n_del, replace=False))
                rem = np.setdiff1d(all_test, deleted)
                if len(rem) > C.MAX_TEST_USERS:
                    rem = np.sort(np.random.default_rng(rep).choice(rem, C.MAX_TEST_USERS, replace=False))
                spr = reduced(sp, deleted)
                o_metrics, ref_top = evaluate(orig, sp, rem)
                rec = {"key": key, "selection": sel, "fraction": frac, "rep": rep,
                       "n_deleted": int(n_del),
                       "deleted_active_share": float(sp.user_group[deleted].mean()),
                       "deleted_train_share": float(1 - len(spr.train) / len(sp.train)),
                       "conditions": {"original": o_metrics}}
                kw = {"mu": mu} if a.model == "ALS" else {}
                retr = build(a.model, hp, 0).fit(spr, **kw)
                rec["conditions"]["retrain"], _ = evaluate(retr, sp, rem, ref_top)
                init = (orig.P, orig.Q, orig.bu, orig.bi) if a.model == "ALS" else (orig.P, orig.Q)
                for j in (1, 3):
                    w = build(a.model, dict(hp, iters=j), 0).fit(spr, init=init, **kw)
                    rec["conditions"][f"warm{j}"], wtop = evaluate(w, sp, rem, ref_top)
                    # distance of the approximate model from exact unlearning
                    _, rtop = evaluate(retr, sp, rem)
                    jac = np.mean([len(set(x) & set(y)) / len(set(x) | set(y)) for x, y in zip(wtop, rtop)])
                    rec["conditions"][f"warm{j}"]["jaccard_to_retrain"] = float(jac)
                ex_users = np.random.default_rng(7 + rep).choice(rem, min(a.expl_users, len(rem)), replace=False)
                rec["expl"] = expl_change(orig, retr, ex_users)
                rec["secs"] = round(time.time() - t0, 1)
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                d = rec["conditions"]
                print(key, "UGF orig/retrain", round(d["original"]["UGF"], 4), round(d["retrain"]["UGF"], 4),
                      "churn", round(d["retrain"]["churn_all"], 4), f"{rec['secs']}s", flush=True)


if __name__ == "__main__":
    main()
