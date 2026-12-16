# Group-clustered deletion and exact ALS unlearning

Code for the paper "Collateral effects of clustered deletion requests in exact matrix-factorization unlearning" (under review).

The scripts delete groups of users' interactions (random, by gender, by activity), retrain ALS and iALS exactly, and measure how recommendations and explanations of the remaining users change, compared with seed noise and with warm-start unlearning.

> **Note.** The exact deletion module (`rsbench/cf.py`: exact fold-in after deleting
> interactions, and the explainers built on it) belongs to a separate method that is
> still under review. It is not included in this release yet; the module here only
> contains its interface and raises an error when called, so the experiment scripts
> that need it cannot run until it is added after that work is published. The models,
> data preparation, aggregation, tests and table scripts are complete.

## Setup

Python 3.12 on CPU. All experiments in the paper ran on one Windows 11 desktop
with 4 to 8 threads.

```
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

On Windows with an MKL build of NumPy you may need `set KMP_DUPLICATE_LIB_OK=TRUE`.
Every script resumes from the result files it finds, so a run can be stopped and
restarted.

## Data

Download the raw files yourself (their licences do not allow redistribution) and
place them under `data/raw/`:

| Dataset | File(s) expected in `data/raw/` | Source |
|---|---|---|
| MovieLens-1M | `ml-1m/ratings.dat`, `ml-1m/movies.dat`, `ml-1m/users.dat` | https://grouplens.org/datasets/movielens/1m/ |
| Amazon Books | `Books_rating.csv` (columns `Id, Title, User_id, review/score, review/time`) | Kaggle, "Amazon Books Reviews": https://www.kaggle.com/datasets/mohamedbakhet/amazon-books-reviews |
| Douban movies | `moviereviews_cleaned.txt` (tab-separated, columns `user_id, movie_id, rating, time`) | Kaggle, "Douban dataset (rating+review+side information)", research use only: https://www.kaggle.com/datasets/fengzhujoey/douban-datasetratingreviewside-information |
| Yelp | `yelp_extracted/yelp_academic_dataset_review.json`, `yelp_extracted/yelp_academic_dataset_business.json` | https://business.yelp.com/data/resources/open-dataset/ |

Then build the processed benchmarks (k-core filtering, Amazon edition merging):

```
python prepare_data.py              # or e.g.  python prepare_data.py ml1m
```

This writes `data/processed/`. Set `RSBENCH_DATA` to use another folder.
Results go to `results/` (set `RSBENCH_RESULTS` to change it).

Yelp is not needed for this paper.

## Reproducing the paper

Hyper-parameters of ALS and iALS were tuned on the validation split:

```
python -m experiments.tune_als --datasets ml1m,amazon,douban,yelp --models ALS,iALS
```

```
python -m experiments.p5_unlearning --dataset ml1m --model iALS --k 128 --lam 100 --alpha 1 --reps 5
python -m experiments.p5_unlearning --dataset ml1m --model ALS --k 128 --lam 30 --reps 5
python -m experiments.p5_unlearning --dataset amazon --model iALS --k 128 --lam 100 --alpha 5 --reps 5
python -m experiments.p5_unlearning --dataset douban --model iALS --k 128 --lam 100 --alpha 1 --reps 5
python -m experiments.p5_mechanism --dataset ml1m --model iALS --k 128 --lam 100 --alpha 1 --fractions 0.1,0.2 --reps 2
python -m experiments.p5_mechanism --dataset douban --model iALS --k 128 --lam 100 --alpha 1 --fractions 0.1,0.2 --reps 2
python -m experiments.p5_mechanism --dataset ml1m --model ALS --k 128 --lam 30 --fractions 0.1,0.2 --reps 2
python analysis/agg_p5.py
python analysis/tables_p5.py
python analysis/mech_p5.py
```

## Outputs

`analysis/out/` holds the aggregated CSV files. Table and figure scripts write
LaTeX tables and PDF figures to `paper/` (set `PAPER_DIR` to change it). No
number in the paper is typed by hand: every table is produced by these scripts.

## Citation

[Citation to be added after publication.]

## Licence

MIT (see `LICENSE`). The datasets keep their own licences and terms of use.
