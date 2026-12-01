"""Interpretable comparator: Explainable Boosting Machine on PTB-XL+ features
(thesis Section 3.3.6). Trained on the same folds; explained by its shape
functions and by KernelSHAP. A reference point only, not part of the model.
"""
import os

import numpy as np
import pandas as pd


def load_ptbxl_plus_features(root, ecg_ids, table="12sl_features.csv", max_missing=0.3):
    """Return a DataFrame of numeric features, one row per ecg_id (in order).

    root: the PTB-XL+ folder (containing features/). Columns with more than
    max_missing missing values are dropped; remaining gaps are filled with the
    training median later (see impute()).
    """
    df = pd.read_csv(os.path.join(root, "features", table))
    id_col = next((c for c in df.columns if "ecg_id" in c.lower()), df.columns[0])
    df = df.set_index(id_col)
    df = df.select_dtypes(include=[np.number])
    df = df.reindex(ecg_ids)
    keep = df.columns[df.isna().mean() <= max_missing]
    return df[keep]


def impute(train_df, *others):
    """Fill missing values with the training-fold median (no leakage)."""
    med = train_df.median()
    return [train_df.fillna(med)] + [o.fillna(med) for o in others]


# Settings chosen so one EBM trains in a few minutes on a free Colab CPU.
# InterpretML's defaults (14 outer bags, 3 x n_features pairwise interactions,
# one CPU core) take many hours with ~780 PTB-XL+ features. Report these
# settings in Chapter 4.
EBM_SETTINGS = {"outer_bags": 4, "interactions": 10, "max_bins": 256, "n_jobs": -1}


def train_ebm(features, labels, class_names, seed=0, save_dir=None, **kwargs):
    """Fit one EBM per superclass with InterpretML. Returns a dict name -> model.

    If save_dir is given, each finished class is saved there at once
    (ebm_<class>.pkl) and skipped on the next run, so a Colab disconnect
    only loses the class in progress.
    """
    import pickle
    import time
    from interpret.glassbox import ExplainableBoostingClassifier
    settings = {**EBM_SETTINGS, **kwargs}
    models = {}
    for c, name in enumerate(class_names):
        path = os.path.join(save_dir, f"ebm_{name}.pkl") if save_dir else None
        if path and os.path.exists(path):
            with open(path, "rb") as f:
                models[name] = pickle.load(f)
            print(f"  EBM for {name}: already trained, loaded")
            continue
        t0 = time.time()
        print(f"  training EBM for {name} ...", flush=True)
        ebm = ExplainableBoostingClassifier(random_state=seed, **settings)
        ebm.fit(features, labels[:, c])
        models[name] = ebm
        if path:
            os.makedirs(save_dir, exist_ok=True)
            with open(path, "wb") as f:
                pickle.dump(ebm, f)
        print(f"  EBM for {name} done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return models


def predict_ebm(models, features):
    """Return probabilities (n, n_classes) in the order of the dict."""
    return np.stack([m.predict_proba(features)[:, 1] for m in models.values()], axis=1)


def kernel_shap_ebm(model, background, X, nsamples=200):
    """KernelSHAP attributions for one EBM (tabular features)."""
    import shap
    f = lambda d: model.predict_proba(pd.DataFrame(d, columns=background.columns))[:, 1]
    bg = shap.kmeans(background, 25)
    explainer = shap.KernelExplainer(f, bg)
    return explainer.shap_values(X, nsamples=nsamples)
