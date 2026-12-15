"""Nested cross-validation split by scan; all preprocessing is fitted on training data only."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config as C

EXPERIMENTS = {
    "A_wavelet": ("wav_",),
    "B_fft": ("fft_",),
    "C_glcm": ("glcm_",),
    "D_fusion": ("wav_", "fft_", "glcm_"),
    "E_intensity_baseline": ("int_",),
    "F_shape": ("shape_",),
    "G_fusion_shape": ("wav_", "fft_", "glcm_", "shape_"),
}


def make_model(name, n_features):
    ks = sorted({k for k in (8, 16, 32) if k < n_features}) + ["all"]
    if name == "SVM":
        clf = SVC(kernel="rbf", class_weight="balanced")
        grid = {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01]}
    else:
        clf = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                     random_state=C.SEED, n_jobs=1)
        grid = {"clf__min_samples_leaf": [1, 3, 5]}
    pipe = Pipeline([("scale", StandardScaler()), ("select", SelectKBest(f_classif)), ("clf", clf)])
    return pipe, {"select__k": ks, **grid}


def run(features, meta, negative_kind, importance=False):
    idx = meta.index[meta.kind.isin(["pos", negative_kind])].to_numpy()
    y = (meta.kind.loc[idx] == "pos").to_numpy().astype(int)
    groups = meta.scan.loc[idx].to_numpy()
    outer = StratifiedGroupKFold(C.N_FOLDS, shuffle=True, random_state=C.SEED)
    splits = list(outer.split(idx, y, groups))   # same folds for every experiment
    preds, imps = [], []
    for exp, prefixes in EXPERIMENTS.items():
        cols = [c for c in features.columns if c.startswith(prefixes)]
        X = features.loc[idx, cols].to_numpy()
        for model_name in ("SVM", "RF"):
            for fold, (tr, te) in enumerate(splits):
                assert not set(groups[tr]) & set(groups[te]), "data leakage between train and test"
                pipe, grid = make_model(model_name, len(cols))
                inner = StratifiedGroupKFold(3, shuffle=True, random_state=C.SEED)
                search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner, n_jobs=-1)
                search.fit(X[tr], y[tr], groups=groups[tr])
                if model_name == "SVM":
                    score = search.decision_function(X[te]); label = (score > 0).astype(int)
                else:
                    score = search.predict_proba(X[te])[:, 1]; label = (score > 0.5).astype(int)
                preds.append(pd.DataFrame(dict(experiment=exp, model=model_name, fold=fold,
                                               sample=idx[te], scan=groups[te], y=y[te],
                                               score=score, pred=label)))
                if importance and exp == "G_fusion_shape" and model_name == "RF":
                    r = permutation_importance(search.best_estimator_, X[te], y[te],
                                               scoring="roc_auc", n_repeats=10, random_state=C.SEED)
                    imps.append(pd.Series(r.importances_mean, index=cols))
    imp = pd.concat(imps, axis=1).mean(axis=1).sort_values(ascending=False) if imps else None
    return pd.concat(preds, ignore_index=True), imp
