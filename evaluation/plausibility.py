"""Clinical plausibility analysis (thesis Section 3.5.4, RQ3 and H3).

Each of the 60 study cases is shown once, with its real explanation map.
Plausibility is the mean cardiologist rating (Equation 4),

    P = (1 / (N * R)) * sum over cases n and raters r of s[n, r],

with a 95% confidence interval that resamples cases. H3 is tested by comparing
the per-case mean ratings with the scale midpoint (3 = "partly"). The module
also gives the Jaccard overlap of rater-marked cells with the model's top-k
cells and inter-rater agreement (weighted Cohen's kappa or Krippendorff's
alpha).

There are no control (randomised) maps in this design. The objective check
that the maps depend on the model, which control maps would otherwise give,
comes from the randomisation checks in notebook 05 (Table 4.8).

Ratings are kept in a "long" table with one row per rater x map:
    case_id, map_id, rater, rating (1-5), useful ('Yes'/'No')
Rater data are collected only after HREC approval and are never committed.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score


def make_rating_packet(case_ids, seed=0):
    """Put the cases in a random order, one real map per case.

    The random order stops cases of the same class appearing together.
    Returns (sheet, key). `sheet` (map_id, case_id) goes to the raters;
    `key` (map_id, case_id) maps booklet pages to cases.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(case_ids))
    key = pd.DataFrame({"case_id": [case_ids[i] for i in order]})
    key.insert(0, "map_id", [f"M{i + 1:03d}" for i in range(len(key))])
    sheet = key[["map_id", "case_id"]].copy()
    sheet["rating_1_to_5"] = ""
    sheet["useful_in_nigerian_practice_yes_no"] = ""
    sheet["comments"] = ""
    return sheet, key


def mean_plausibility(ratings, midpoint=3, n_boot=5000, seed=0):
    """Equation 4: mean rating of the real maps, with a 95% CI and the H3 test.

    The CI resamples cases (each case keeps all its raters), so repeated
    ratings of the same case are not treated as independent. H3 is tested
    with a one-sided Wilcoxon signed-rank test of the per-case mean ratings
    against `midpoint`.
    """
    df = ratings.copy()
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df = df.dropna(subset=["rating"])
    if df.empty:
        raise ValueError(
            "No ratings found. The rating forms are probably still blank: fill in the "
            "rating_1_to_5 column of each rater's form (or set QUICK_TEST = True in the "
            "setup cell to test with made-up ratings) and run the notebook again.")
    per_case = df.groupby("case_id")["rating"].mean().to_numpy()
    rng = np.random.default_rng(seed)
    boots = [per_case[rng.integers(0, len(per_case), len(per_case))].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    from scipy.stats import wilcoxon
    diff = per_case - midpoint
    p = float(wilcoxon(diff, alternative="greater").pvalue) if np.any(diff != 0) else 1.0
    return {"mean": float(df["rating"].mean()), "ci_low": float(lo), "ci_high": float(hi),
            "n_cases": int(len(per_case)), "n_ratings": int(len(df)),
            "share_4_or_5": float((df["rating"] >= 4).mean()),
            "midpoint": midpoint, "wilcoxon_p": p}


def jaccard_overlap(rater_cells, model_grid, k=None):
    """Jaccard index between the rater's marked cells and the model's top-k cells.

    rater_cells: 5 x 12 array of 0/1 marks. k defaults to the number of cells
    the rater marked.
    """
    r = np.asarray(rater_cells).reshape(-1).astype(bool)
    k = int(k or max(r.sum(), 1))
    m = np.zeros_like(r)
    m[np.argsort(-np.asarray(model_grid).reshape(-1))[:k]] = True
    union = (r | m).sum()
    return float((r & m).sum() / union) if union else 0.0


def krippendorff_alpha_interval(matrix):
    """Krippendorff's alpha (interval metric) for a raters x items matrix.

    NaN marks a missing rating. The interval metric uses squared
    differences, the counterpart of quadratic weighting in kappa.
    """
    data = np.asarray(matrix, dtype=float)
    values, pairs_d, n_pairable = [], 0.0, 0
    units = [col[~np.isnan(col)] for col in data.T]
    units = [u for u in units if len(u) >= 2]
    all_vals = np.concatenate(units)
    n = len(all_vals)
    do = sum(((u[:, None] - u[None, :]) ** 2).sum() / (len(u) - 1) for u in units) / n
    de = ((all_vals[:, None] - all_vals[None, :]) ** 2).sum() / (n * (n - 1))
    return float(1 - do / de) if de > 0 else 1.0


def inter_rater_agreement(ratings):
    """Quadratic-weighted Cohen's kappa (2 raters) or Krippendorff's alpha (3+)."""
    wide = ratings.pivot_table(index="map_id", columns="rater", values="rating")
    raters = list(wide.columns)
    if len(raters) == 2:
        both = wide.dropna()
        k = cohen_kappa_score(both[raters[0]].astype(int), both[raters[1]].astype(int),
                              weights="quadratic")
        return {"measure": "quadratic-weighted Cohen's kappa", "value": float(k)}
    return {"measure": "Krippendorff's alpha (interval)",
            "value": krippendorff_alpha_interval(wide.T.to_numpy())}
