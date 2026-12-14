"""P5 mechanism table from results/p5/mechanism_*.jsonl (experiments/p5_mechanism.py).

For each dataset/model, selection and fraction (mean over deletion draws):
  rho        Spearman correlation, over remaining users, between the churn predicted
             by one exact item half-step (Proposition 1) and the exact churn
  in-out     in-group minus out-group churn, exact and half-step
Writes analysis/out/p5_mechanism.csv and tables/mechanism.tex in the P5 manuscript.
"""
import glob
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MS = os.path.join(os.environ.get("PAPER_DIR", os.path.join(ROOT, "paper")))
NAMES = {("ml1m", "iALS"): "MovieLens-1M / iALS", ("ml1m", "ALS"): "MovieLens-1M / ALS",
         ("douban", "iALS"): "Douban / iALS", ("amazon", "iALS"): "Amazon / iALS"}
SELN = {"random": "Random", "gender0": "Gender F/--", "gender1": "Gender M", "active": "Active",
        "inactive": "Inactive"}
ORDER = list(SELN)


def main():
    rows = []
    for f in glob.glob(os.path.join(ROOT, "results", "p5", "mechanism_*.jsonl")):
        if "alignonly" in f:
            continue
        rows += [json.loads(l) for l in open(f)]
    D = pd.DataFrame(rows)
    D = D[D.inout_exact.notna() | (D.selection == "random")]
    g = D.groupby(["dataset", "model", "selection", "fraction"])
    S = g.agg(n=("rep", "count"), rho=("spearman_half_exact", "mean"),
              inout_exact=("inout_exact", "mean"), inout_half=("inout_half", "mean"),
              churn=("churn_mean", "mean"), half=("half_churn_mean", "mean")).reset_index()
    S.to_csv(os.path.join(ROOT, "analysis", "out", "p5_mechanism.csv"), index=False)
    lines = [r"\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
             r"\caption{Mechanism check. $\rho$: Spearman correlation over remaining users between the churn "
             r"predicted by one exact item half-step on the remaining data (Proposition~\ref{prop:halfstep}, "
             r"original user factors) and the churn after exact retraining. In$-$out: churn of the remaining "
             r"members of the deleted group minus churn of the other users, after exact retraining and after "
             r"the half-step. Means over two deletion draws.}\label{tab:mechanism}",
             r"\begin{tabular}{lllrrr}\toprule",
             r"Data / model & Deletion & $f$ & $\rho$ & In$-$out (exact) & In$-$out (half-step)\\\midrule"]
    first_block = True
    for key in [("ml1m", "iALS"), ("ml1m", "ALS"), ("douban", "iALS")]:
        d = S[(S.dataset == key[0]) & (S.model == key[1])]
        if d.empty:
            continue
        if not first_block:
            lines.append(r"\midrule")
        first_block = False
        d = d.assign(o=d.selection.map(ORDER.index)).sort_values(["o", "fraction"])
        lab = NAMES[key]
        for r in d.itertuples():
            ie = "--" if pd.isna(r.inout_exact) else f"{r.inout_exact:+.3f}"
            ih = "--" if pd.isna(r.inout_half) else f"{r.inout_half:+.3f}"
            lines.append(f"{lab} & {SELN[r.selection]} & {r.fraction:.2f} & {r.rho:.2f} & {ie} & {ih}\\\\")
            lab = ""
    lines.append(r"\bottomrule\end{tabular}\end{table}")
    with open(os.path.join(MS, "tables", "mechanism.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    pd.set_option("display.width", 200)
    print(S.round(3).to_string())


if __name__ == "__main__":
    main()
