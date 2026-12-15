"""Figures for the paper."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pywt
from sklearn.metrics import confusion_matrix

from . import config as C
from .features import normalize

NAMES = {"pos": "Nodule", "hard": "Hard negative", "easy": "Easy negative"}


def save(fig, path):
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def pipeline_figure(out):
    """Horizontal block diagram of the whole method."""
    steps = ["CT slices\n+ lung and\nnodule masks",
             "ROI extraction\n64x64: nodule,\nhard and random\nnegatives",
             "Features\nDWT | FFT | GLCM\n+ center-focused\nshape descriptors",
             "SVM / Random Forest\nnested CV\ngrouped by scan",
             "AUC, F1, sensitivity,\nspecificity\n+ scan-level\nbootstrap CI"]
    fig, ax = plt.subplots(figsize=(11, 2.3))
    ax.axis("off"); ax.set_xlim(0, len(steps)); ax.set_ylim(0, 1)
    for i, text in enumerate(steps):
        ax.add_patch(FancyBboxPatch((i + 0.06, 0.1), 0.78, 0.8, boxstyle="round,pad=0.02",
                                    fc="#e8f0fa", ec="#2b5c8a"))
        ax.text(i + 0.45, 0.5, text, ha="center", va="center", fontsize=9)
        if i < len(steps) - 1:
            ax.annotate("", xy=(i + 1.04, 0.5), xytext=(i + 0.87, 0.5), arrowprops=dict(arrowstyle="->"))
    save(fig, out / "figure1_pipeline.png")


def roi_examples(rois, meta, out, n=8):
    rng = np.random.default_rng(C.SEED)
    pairs = rng.choice(meta.pair.unique(), size=min(n, meta.pair.nunique()), replace=False)
    fig, axes = plt.subplots(3, len(pairs), figsize=(1.6 * len(pairs), 5.2), squeeze=False)
    for r, kind in enumerate(("pos", "hard", "easy")):
        for c, p in enumerate(pairs):
            i = meta.index[(meta.pair == p) & (meta.kind == kind)][0]
            axes[r, c].imshow(normalize(rois[i]), cmap="gray", vmin=0, vmax=1)
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
        axes[r, 0].set_ylabel(NAMES[kind])
    save(fig, out / "figure_roi_examples.png")


def suspicious_masks(rois, meta, out, n_cols=8):
    """All nodule ROIs whose mask lies mostly on air, for visual inspection."""
    idx = meta.index[(meta.kind == "pos") & (meta.mask_mean_hu < C.SUSPICIOUS_MASK_HU)]
    if len(idx) == 0:
        return
    n_rows = int(np.ceil(len(idx) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.6 * n_cols, 1.8 * n_rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), idx):
        ax.imshow(normalize(rois[i]), cmap="gray", vmin=0, vmax=1)
        ax.plot(C.ROI_SIZE // 2, C.ROI_SIZE // 2, "r+", ms=6)
        ax.set_title(f"{meta.mask_mean_hu[i]:.0f} HU", fontsize=8)
    save(fig, out / "figure_suspicious_masks.png")


def median_nodule(meta):
    pos = meta[meta.kind == "pos"]
    return pos.index[(pos.area - pos.area.median()).abs().argmin()]


def wavelet_figure(rois, meta, out):
    x = normalize(rois[median_nodule(meta)])
    ll, (lh, hl, hh) = pywt.dwt2(x, "haar", mode="periodization")
    fig, axes = plt.subplots(1, 5, figsize=(13, 3))
    for ax, img, title in zip(axes, (x, ll, lh, hl, hh), ("ROI", "LL", "LH", "HL", "HH")):
        ax.imshow(img if title in ("ROI", "LL") else np.abs(img), cmap="gray")
        ax.set_title(title); ax.axis("off")
    save(fig, out / "figure2_wavelet.png")


def spectrum_figure(rois, meta, out):
    n = C.ROI_SIZE
    win = np.outer(np.hanning(n), np.hanning(n))
    mean_spec = {}
    for kind in ("pos", "hard", "easy"):
        acc = 0
        idx = meta.index[meta.kind == kind]
        for i in idx:
            x = normalize(rois[i])
            acc = acc + np.abs(np.fft.fftshift(np.fft.fft2((x - x.mean()) * win))) ** 2
        mean_spec[kind] = np.log1p(acc / len(idx))
    vmax = max(s.max() for s in mean_spec.values())
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    for ax, (kind, s) in zip(axes, mean_spec.items()):
        im = ax.imshow(s, cmap="magma", vmin=0, vmax=vmax)
        ax.set_title(f"{NAMES[kind]} (mean)"); ax.axis("off")
    fig.colorbar(im, ax=axes, shrink=0.8, label="log(1 + power)")
    save(fig, out / "figure3_spectra.png")


def comparison_figure(tables, out):
    fig, axes = plt.subplots(1, len(tables), figsize=(7.5 * len(tables), 4), sharey=True, squeeze=False)
    for ax, (task, t) in zip(axes[0], tables.items()):
        exps = sorted(t.experiment.unique())
        for off, model in ((-0.2, "SVM"), (0.2, "RF")):
            d = t[t.model == model].set_index("experiment").loc[exps]
            lo, hi = zip(*[map(float, s.split("-")) for s in d.AUC_95CI])
            err = np.abs(np.array([d.AUC - np.array(lo), np.array(hi) - d.AUC]))
            ax.bar(np.arange(len(exps)) + off, d.AUC, 0.38, yerr=err, capsize=3, label=model)
        ax.set_xticks(range(len(exps)), ["Wavelet", "FFT", "GLCM", "Fusion", "Intensity", "Shape", "Fusion\n+ Shape"])
        ax.set_title(f"Nodule vs {task} negatives"); ax.set_ylim(0, 1.05)
        ax.axhline(0.5, color="gray", lw=0.8, ls="--")
    axes[0, 0].set_ylabel("AUC (95% CI)"); axes[0, 0].legend(loc="lower left")
    save(fig, out / "figure4_comparison.png")


def confusion_figure(preds, out):
    fig, axes = plt.subplots(len(preds), 2, figsize=(6, 2.9 * len(preds)), squeeze=False)
    for row, (task, p) in zip(axes, preds.items()):
        for ax, model in zip(row, ("SVM", "RF")):
            d = p[(p.experiment == "G_fusion_shape") & (p.model == model)]
            cm = confusion_matrix(d.y, d.pred, labels=[0, 1])
            ax.imshow(cm, cmap="Blues")
            for (i, j), v in np.ndenumerate(cm):
                ax.text(j, i, v, ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
            ax.set_title(f"{model}, {task} (fusion + shape)", fontsize=9)
            ax.set_xticks([0, 1], ["Neg", "Nodule"]); ax.set_yticks([0, 1], ["Neg", "Nodule"])
            ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    fig.tight_layout()
    save(fig, out / "figure5_confusion.png")


def importance_figure(imp, task, out):
    top = imp.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top.index, top.values, color="#2b5c8a")
    ax.set_xlabel("Permutation importance (AUC drop, test folds)")
    ax.set_title(f"Fusion + shape, RF, {task} negatives")
    save(fig, out / f"figure6_importance_{task}.png")


def error_figure(rois, meta, preds, task, out, n=6):
    d = preds[(preds.experiment == "G_fusion_shape") & (preds.model == "SVM")]
    groups = {"False negative": d[(d.y == 1) & (d.pred == 0)].sort_values("score"),
              "False positive": d[(d.y == 0) & (d.pred == 1)].sort_values("score", ascending=False)}
    fig, axes = plt.subplots(2, n, figsize=(1.7 * n, 3.8))
    for row, (name, g) in zip(axes, groups.items()):
        samples = list(g["sample"].head(n))
        for k, ax in enumerate(row):
            ax.set_xticks([]); ax.set_yticks([])
            if k < len(samples):
                ax.imshow(normalize(rois[samples[k]]), cmap="gray", vmin=0, vmax=1)
        row[0].set_ylabel(f"{name}\n(n={len(g)})", fontsize=8)
    save(fig, out / f"figure7_errors_{task}.png")
