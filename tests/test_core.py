"""Unit tests for the core numerical code. Run with:  python -m pytest tests   (or: python tests/test_core.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C                                   # noqa: E402
from src.evaluate import bootstrap_metrics                    # noqa: E402
from src.features import extract_all, spectral_shape          # noqa: E402


def _blob(kind, n=C.ROI_SIZE):
    yy, xx = np.indices((n, n)) - n / 2
    if kind == "round":
        m = (yy ** 2 + xx ** 2) < 8 ** 2
    else:  # elongated, vessel-like
        m = (np.abs(yy) < 2) & (np.abs(xx) < 20)
    return 0.1 + 0.6 * m.astype(float)


def test_anisotropy_separates_round_from_linear():
    round_a, _ = spectral_shape(_blob("round")[16:48, 16:48])
    line_a, _ = spectral_shape(_blob("line")[16:48, 16:48])
    assert round_a < 0.3 < 0.7 < line_a


def test_feature_groups_and_finiteness():
    rng = np.random.default_rng(0)
    rois = np.stack([_blob(k) * 1400 - 1000 + rng.normal(0, 20, (C.ROI_SIZE,) * 2)
                     for k in ("round", "line", "round")])
    f = extract_all(rois)
    counts = {p: sum(c.startswith(p) for c in f) for p in ("wav_", "fft_", "glcm_", "shape_", "int_")}
    assert counts == {"wav_": 28, "fft_": 10, "glcm_": 6, "shape_": 6, "int_": 8}
    assert np.isfinite(f.to_numpy()).all()


def test_bootstrap_metrics_match_sklearn():
    r = np.random.default_rng(1)
    d = pd.DataFrame(dict(y=r.integers(0, 2, 300), score=np.round(r.random(300), 1),
                          fold=r.integers(0, 5, 300), pred=r.integers(0, 2, 300)))
    w = r.integers(0, 4, 300).astype(float)
    out = bootstrap_metrics(d, w[None, :]).iloc[0]
    auc = sum(w[d.fold == k].sum() * roc_auc_score(d.y[d.fold == k], d.score[d.fold == k],
                                                   sample_weight=w[d.fold == k]) for k in range(5)) / w.sum()
    assert abs(out.AUC - auc) < 1e-9
    assert abs(out.F1 - f1_score(d.y, d.pred, sample_weight=w)) < 1e-9


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
