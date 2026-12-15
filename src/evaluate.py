"""Metrics and 95% confidence intervals from a cluster bootstrap (resampling unit = scan)."""
import numpy as np
import pandas as pd

from . import config as C


# the first comparison is the primary one: does adding the shape descriptors help?
COMPARISONS = [("G_fusion_shape", "D_fusion"), ("G_fusion_shape", "E_intensity_baseline"),
               ("D_fusion", "A_wavelet"), ("D_fusion", "B_fft"), ("D_fusion", "C_glcm"),
               ("D_fusion", "E_intensity_baseline")]


def bootstrap_metrics(d, W):
    """Metrics of one experiment for every row of W (resamples x samples weights)."""
    y, p = d.y.to_numpy(), d.pred.to_numpy()
    score, fold = d.score.to_numpy(), d.fold.to_numpy()

    # weighted mean of per-fold AUC (scores from different folds are never pooled)
    total, weight = np.zeros(len(W)), np.zeros(len(W))
    for k in np.unique(fold):
        pos, neg = np.flatnonzero((fold == k) & (y == 1)), np.flatnonzero((fold == k) & (y == 0))
        diff = score[pos][:, None] - score[neg][None, :]
        wins = (diff > 0) + 0.5 * (diff == 0)
        wp, wn = W[:, pos], W[:, neg]
        pairs = wp.sum(1) * wn.sum(1)
        valid = pairs > 0
        n = (wp.sum(1) + wn.sum(1)) * valid
        total += n * ((wp @ wins) * wn).sum(1) / np.where(valid, pairs, 1)
        weight += n

    def ratio(num, den):
        return num / np.where(den > 0, den, 1)

    tp = W @ ((y == 1) & (p == 1)).astype(float)
    tn = W @ ((y == 0) & (p == 0)).astype(float)
    fp = W @ ((y == 0) & (p == 1)).astype(float)
    fn = W @ ((y == 1) & (p == 0)).astype(float)
    return pd.DataFrame(dict(AUC=np.where(weight > 0, ratio(total, weight), np.nan),
                             F1=ratio(2 * tp, 2 * tp + fp + fn),
                             Sensitivity=ratio(tp, tp + fn),
                             Specificity=ratio(tn, tn + fp)))


def summarize(preds):
    scans = np.sort(preds.scan.unique())
    rng = np.random.default_rng(C.SEED)
    draws = rng.multinomial(len(scans), np.ones(len(scans)) / len(scans), size=C.N_BOOT)
    table, boot_auc, point_auc = [], {}, {}
    for (exp, model), d in preds.groupby(["experiment", "model"], sort=True):
        d = d.sort_values("sample")
        code = np.searchsorted(scans, d.scan.to_numpy())
        point = bootstrap_metrics(d, np.ones((1, len(d)))).iloc[0].to_dict()
        boots = bootstrap_metrics(d, draws[:, code].astype(float))
        entry = dict(experiment=exp, model=model)
        for k, v in point.items():
            lo, hi = np.nanpercentile(boots[k], [2.5, 97.5])
            entry[k] = round(float(v), 3)
            entry[f"{k}_95CI"] = f"{lo:.3f}-{hi:.3f}"
        table.append(entry)
        boot_auc[exp, model] = boots.AUC.to_numpy()
        point_auc[exp, model] = point["AUC"]

    ablation = []
    for model in ("SVM", "RF"):
        for first, other in COMPARISONS:
            diff = boot_auc[first, model] - boot_auc[other, model]
            diff = diff[~np.isnan(diff)]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            p = min(1.0, 2 * (min((diff <= 0).sum(), (diff >= 0).sum()) + 1) / (len(diff) + 1))
            ablation.append(dict(model=model, comparison=f"{first} - {other}",
                                 delta_AUC=round(float(point_auc[first, model] - point_auc[other, model]), 3),
                                 CI95=f"{lo:.3f} to {hi:.3f}", p_bootstrap=float(p)))
    ab = pd.DataFrame(ablation)
    # Holm correction for multiple comparisons
    order = ab.p_bootstrap.to_numpy().argsort()
    adj = np.maximum.accumulate(ab.p_bootstrap.to_numpy()[order] * (len(ab) - np.arange(len(ab))))
    ab.loc[order, "p_holm"] = np.minimum(adj, 1)
    return pd.DataFrame(table), ab
