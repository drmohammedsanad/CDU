"""P5 tables and figure from analysis/out/p5_raw.csv (run agg_p5.py first).

Writes into the manuscript folder:
  tables/data.tex      dataset statistics
  tables/churn.tex     churn of remaining users by selection and fraction (+ seed noise)
  tables/ingroup.tex   in-group vs out-group churn for clustered deletions (paired t, Holm)
  tables/quality.tex   change in accuracy, fairness and exposure vs random deletion (Welch t, Holm)
  tables/expl.tex      explanation change and warm-start gap
  figures/ingroup.pdf  in-group minus out-group churn by fraction
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rsbench.stats import holm  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
MS = os.path.join(os.environ.get("PAPER_DIR", os.path.join(ROOT, "paper")))
DATA_STATS = os.path.join(os.environ.get("RSBENCH_DATA", os.path.join(ROOT, "data", "processed")),
                          "stats.json")
DS = {"ml1m": "MovieLens-1M", "amazon": "Amazon", "douban": "Douban"}
MOD = {"iALS": "iALS", "ALS": "ALS"}
SEL = ["random", "gender0", "gender1", "active", "inactive"]
SELN = {"random": "Random", "gender0": "Gender F/--", "gender1": "Gender M", "active": "Active",
        "inactive": "Inactive", "seed noise": "Seed noise"}
INOUT = {"gender0": ("churn_gender0", "churn_gender1"), "gender1": ("churn_gender1", "churn_gender0"),
         "active": ("churn_active", "churn_inactive"), "inactive": ("churn_inactive", "churn_active")}
FR = [0.05, 0.1, 0.2]


def pm(x, d=3):
    x = x.dropna()
    if not len(x):
        return "--"
    return f"{x.mean():.{d}f} $\\pm$ {x.std(ddof=1):.{d}f}" if len(x) > 1 else f"{x.mean():.{d}f}"


def ptxt(p):
    return "--" if not np.isfinite(p) else ("$<$0.001" if p < 0.001 else f"{p:.3f}")


def write(name, lines):
    os.makedirs(os.path.dirname(os.path.join(MS, name)), exist_ok=True)
    with open(os.path.join(MS, name), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def data_table(df):
    st = json.load(open(DATA_STATS))
    lines = [r"\begin{table}[t]\centering\small",
             r"\caption{Datasets after $k$-core filtering.}\label{tab:data}",
             r"\begin{tabular}{lrrrrr}\toprule",
             r"Dataset & Users & Items & Ratings & Density (\%) & $k$-core\\\midrule"]
    for ds in DS:
        if ds in st and ds in set(df.dataset):
            s = st[ds]
            lines.append(f"{DS[ds]} & {s['users']:,} & {s['items']:,} & {s['ratings']:,} & "
                         f"{100 * s['density']:.2f} & {s['k_core']}\\\\".replace(",", "{,}"))
    write("tables/data.tex", lines + [r"\bottomrule\end{tabular}\end{table}"])


def runs(df):
    return [(ds, m) for ds in DS for m in MOD if ((df.dataset == ds) & (df.model == m)).any()]


def churn_table(df):
    lines = [r"\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
             r"\caption{Churn of the remaining users (1 $-$ Jaccard of top-10 lists before and after exact "
             r"retraining), mean $\pm$ std over five deletion draws. Seed noise: retraining on unchanged data "
             r"with another initialisation.}\label{tab:churn}",
             r"\begin{tabular}{llrrr}\toprule",
             r"Data / model & Deletion & $f=0.05$ & $f=0.10$ & $f=0.20$\\\midrule"]
    for ds, m in runs(df):
        d = df[(df.dataset == ds) & (df.model == m)]
        first = True
        for sel in SEL + ["seed noise"]:
            x = d[d.selection == sel]
            if x.empty:
                continue
            lab = f"{DS[ds]} / {MOD[m]}" if first else ""
            first = False
            if sel == "seed noise":
                cells = [pm(x.churn_all)] + ["", ""]
                lines.append(f"{lab} & {SELN[sel]} & \\multicolumn{{3}}{{c}}{{{cells[0]}}}\\\\")
                continue
            cells = [pm(x[x.fraction == f].churn_all) for f in FR]
            lines.append(f"{lab} & {SELN[sel]} & " + " & ".join(cells) + "\\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule\end{tabular}\end{table}"
    write("tables/churn.tex", lines)


def ingroup(df):
    rows = []
    for ds, m in runs(df):
        d = df[(df.dataset == ds) & (df.model == m)]
        for sel, (a, b) in INOUT.items():
            for f in FR:
                x = d[(d.selection == sel) & (d.fraction == f)][[a, b]].dropna()
                if len(x) < 2:
                    continue
                dd = x[a] - x[b]
                # same contrast under random deletion of the same size (baseline group gap)
                r = d[(d.selection == "random") & (d.fraction == f)][[a, b]].dropna()
                rd = r[a] - r[b]
                # does the deleted group's in-out contrast exceed the same contrast under random deletion?
                p = stats.ttest_ind(dd, rd, equal_var=False).pvalue if len(rd) > 1 else np.nan
                rows.append({"dataset": ds, "model": m, "selection": sel, "fraction": f, "in": x[a].mean(),
                             "out": x[b].mean(), "diff": dd.mean(),
                             "rand_diff": rd.mean() if len(rd) else np.nan, "p": p, "n": len(dd)})
    T = pd.DataFrame(rows)
    if T.empty:
        return T
    T["p_holm"] = np.nan
    for _, idx in T.groupby(["dataset", "model"]).groups.items():
        ok = T.loc[idx, "p"].dropna()
        T.loc[ok.index, "p_holm"] = holm(ok.values)
    T.to_csv(os.path.join(OUT, "p5_ingroup.csv"), index=False)
    lines = [r"\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
             r"\caption{Churn of the remaining members of the deleted group (in) and of the other users (out). "
             r"Random: the same in$-$out contrast under random deletion of the same size. $p$: Welch $t$ test of "
             r"in$-$out against random over the five draws each, Holm-corrected within each dataset and model.}\label{tab:ingroup}",
             r"\begin{tabular}{lllrrrrr}\toprule",
             r"Data / model & Deletion & $f$ & In & Out & In$-$out & Random & $p_{\mathrm{Holm}}$\\\midrule"]
    for (ds, m), g in T.groupby(["dataset", "model"], sort=False):
        first = True
        for _, r in g.iterrows():
            lab = f"{DS[ds]} / {MOD[m]}" if first else ""
            first = False
            lines.append(f"{lab} & {SELN[r.selection]} & {r.fraction:.2f} & {r['in']:.3f} & {r['out']:.3f} & "
                         f"{r['diff']:+.3f} & {r.rand_diff:+.3f} & {ptxt(r.p_holm)}\\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule\end{tabular}\end{table}"
    write("tables/ingroup.tex", lines)
    return T


def quality(df):
    mets = [("d_NDCG@10", "$\\Delta$NDCG"), ("d_UGF", "$\\Delta$UGF$_{\\mathrm{act}}$"),
            ("d_UGF_gender", "$\\Delta$UGF$_{\\mathrm{gen}}$"), ("d_APLT", "$\\Delta$APLT")]
    mets = [(c, n) for c, n in mets if c in df.columns]
    rows = []
    for ds, m in runs(df):
        d = df[(df.dataset == ds) & (df.model == m)]
        for f in FR:
            rnd = d[(d.selection == "random") & (d.fraction == f)]
            for sel in SEL:
                x = d[(d.selection == sel) & (d.fraction == f)]
                if x.empty:
                    continue
                row = {"dataset": ds, "model": m, "fraction": f, "selection": sel}
                for c, _ in mets:
                    row[c] = x[c].mean()
                    a, b = x[c].dropna(), rnd[c].dropna()
                    row[c + "_p"] = (stats.ttest_ind(a, b, equal_var=False).pvalue
                                     if sel != "random" and len(a) > 1 and len(b) > 1 else np.nan)
                rows.append(row)
    Q = pd.DataFrame(rows)
    for c, _ in mets:
        Q[c + "_ph"] = np.nan
        for _, idx in Q.groupby(["dataset", "model"]).groups.items():
            ok = Q.loc[idx, c + "_p"].dropna()
            if len(ok):
                Q.loc[ok.index, c + "_ph"] = holm(ok.values)
    Q.to_csv(os.path.join(OUT, "p5_quality.csv"), index=False)
    lines = [r"\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{2.5pt}",
             r"\caption{Change after exact retraining (retrained minus original, remaining users), mean over five "
             r"draws, at $f=0.10$ and $f=0.20$. $^{*}$: differs from random deletion of the same size "
             r"(Welch $t$, Holm-corrected within dataset and model, $p<0.05$).}\label{tab:quality}",
             r"\begin{tabular}{lll" + "r" * len(mets) + r"}\toprule",
             r"Data / model & $f$ & Deletion & " + " & ".join(n for _, n in mets) + r"\\\midrule"]
    for (ds, m), g in Q.groupby(["dataset", "model"], sort=False):
        first = True
        for _, r in g[g.fraction.isin([0.1, 0.2])].iterrows():
            lab = f"{DS[ds]} / {MOD[m]}" if first else ""
            first = False
            cells = []
            for c, _ in mets:
                v = r[c]
                star = "$^{*}$" if np.isfinite(r[c + "_ph"]) and r[c + "_ph"] < 0.05 else ""
                cells.append("--" if not np.isfinite(v) else f"{v:+.4f}{star}")
            lines.append(f"{lab} & {r.fraction:.2f} & {SELN[r.selection]} & " + " & ".join(cells) + "\\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule\end{tabular}\end{table}"
    write("tables/quality.tex", lines)


def expl(df):
    lines = [r"\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
             r"\caption{Counterfactual explanations of sampled remaining users and warm-start updates. Changed: "
             r"share of users whose exact deletion set changes (target still in the top-10); dropped: share whose "
             r"target leaves the top-10; flip: share whose explanation changes validity. Warm-$j$: distance "
             r"(1 $-$ top-10 Jaccard) between $j$ warm-start sweeps and exact retraining. Random deletion; mean over "
             r"draws.}\label{tab:expl}",
             r"\begin{tabular}{llrrrrr}\toprule",
             r"Data / model & $f$ & Changed & Dropped & Flip & Warm-1 & Warm-3\\\midrule"]
    for ds, m in runs(df):
        d = df[(df.dataset == ds) & (df.model == m)]
        first = True
        for f in FR + [0.0]:
            x = d[(d.selection == ("random" if f else "seed noise")) & (d.fraction == f)]
            if x.empty:
                continue
            lab = f"{DS[ds]} / {MOD[m]}" if first else ""
            first = False
            ftxt = f"{f:.2f}" if f else "seed noise"
            cell = lambda c: f"{x[c].mean():.3f}" if c in x and x[c].notna().any() else "--"  # noqa: E731
            lines.append(f"{lab} & {ftxt} & {cell('expl_changed')} & {cell('target_dropped')} & "
                         f"{cell('expl_flip')} & {cell('warm1_gap')} & {cell('warm3_gap')}\\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule\end{tabular}\end{table}"
    write("tables/expl.tex", lines)


def figure(T):
    if T.empty:
        return
    keys = list(T.groupby(["dataset", "model"], sort=False).groups)
    fig, axes = plt.subplots(1, len(keys), figsize=(3.3 * len(keys), 2.6), squeeze=False)
    for ax, (ds, m) in zip(axes[0], keys):
        g = T[(T.dataset == ds) & (T.model == m)]
        for sel, mk in zip(INOUT, "osD^"):
            s = g[g.selection == sel].sort_values("fraction")
            if len(s):
                ax.plot(s.fraction, s["diff"], marker=mk, label=SELN[sel])
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_title(f"{DS[ds]} / {MOD[m]}", fontsize=9)
        ax.set_xlabel("deleted fraction $f$")
        ax.set_xticks(FR)
    axes[0][0].set_ylabel("churn in-group $-$ out-group")
    axes[0][-1].legend(fontsize=7)
    fig.tight_layout()
    os.makedirs(os.path.join(MS, "figures"), exist_ok=True)
    fig.savefig(os.path.join(MS, "figures", "ingroup.pdf"))


def main():
    df = pd.read_csv(os.path.join(OUT, "p5_raw.csv"))
    data_table(df)
    churn_table(df)
    T = ingroup(df)
    quality(df)
    expl(df)
    figure(T)
    print("P5 tables/figure written for", runs(df))


if __name__ == "__main__":
    main()
