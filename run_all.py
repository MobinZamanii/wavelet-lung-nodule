"""Run the whole project:   python run_all.py --data data/raw
Data check only:          python run_all.py --data data/raw --check-only
"""
import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from src import config as C
from src import visualization as V
from src.dataset import DP2D
from src.evaluate import summarize
from src.features import extract_all
from src.roi_extraction import build_rois
from src.train import run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with the extracted dataset")
    ap.add_argument("--out", default="results")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    figs, tabs, mets = out / "figures", out / "tables", out / "metrics"
    for d in (figs, tabs, mets):
        d.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading data and extracting ROIs ...")
    ds = DP2D(a.data)
    rois, meta, qc = build_rois(ds)
    pos = meta[meta.kind == "pos"]
    on_air = int((qc.mean_hu_in_mask < C.SUSPICIOUS_MASK_HU).sum())
    info = {"slices": len(ds.meta), "scans": int(ds.meta.original_scan.nunique()),
            "nodule_components_in_masks": len(qc), "usable_nodule_ROIs": len(pos),
            "scans_with_nodule_ROIs": int(pos.scan.nunique()),
            "median_nodule_area_px": float(pos.area.median()),
            "nodule_masks_mostly_on_air": on_air}
    for kind in ("pos", "hard", "easy"):
        info[f"mean_lung_fraction_{kind}"] = round(float(meta[meta.kind == kind].lung_fraction.mean()), 3)
        info[f"median_center_hu_{kind}"] = round(float(meta[meta.kind == kind].center_hu.median()), 1)
    pd.Series(info, name="value").rename_axis("item").to_csv(tabs / "table1_dataset.csv")
    qc.to_csv(tabs / "qc_nodule_masks.csv", index=False)
    meta.to_csv(tabs / "roi_index.csv", index=False)
    print(json.dumps(info, indent=2))
    if on_air > 0.2 * len(qc):
        print("WARNING: more than 20% of nodule masks lie on air. Inspect the ROI figures and stop here.")
    V.roi_examples(rois, meta, figs)
    V.suspicious_masks(rois, meta, figs)
    if a.check_only:
        print(f"Done. Inspect the figures in {figs}")
        return
    if pos.scan.nunique() < 3 * C.N_FOLDS:
        raise SystemExit("Not enough scans with nodules for cross-validation.")

    print("[2/4] Extracting features ...")
    features = extract_all(rois)
    features.to_csv(tabs / "features.csv", index=False)
    groups = {"wav_": "Wavelet energy/entropy", "fft_": "FFT spectral", "glcm_": "GLCM texture",
              "shape_": "Center-focused shape descriptors (proposed)",
              "int_": "Intensity statistics (baseline)"}
    pd.DataFrame([dict(group=v, n_features=sum(c.startswith(k) for c in features),
                       names=", ".join(c for c in features if c.startswith(k)))
                  for k, v in groups.items()]).to_csv(tabs / "table2_features.csv", index=False)

    print("[3/4] Training and evaluation (this takes a while) ...")
    tables, predictions = {}, {}
    for task in ("hard", "easy"):
        preds, imp = run(features, meta, task, importance=True)
        table, ablation = summarize(preds)
        tables[task], predictions[task] = table, preds
        preds.to_csv(mets / f"predictions_{task}.csv", index=False)
        table.to_csv(tabs / f"table3_results_{task}.csv", index=False)
        ablation.to_csv(tabs / f"table4_ablation_{task}.csv", index=False)
        imp.to_csv(tabs / f"importance_{task}.csv", header=["auc_drop"])
        V.importance_figure(imp, task, figs)
        V.error_figure(rois, meta, preds, task, figs)
        print(f"\n=== nodule vs {task} negatives ===")
        print(table[["experiment", "model", "AUC", "AUC_95CI", "F1", "Sensitivity", "Specificity"]]
              .to_string(index=False))
        print("\n" + ablation.to_string(index=False))

    print("\nSensitivity analysis: excluding pairs with suspicious nodule masks ...")
    bad = meta.pair[meta.mask_mean_hu < C.SUSPICIOUS_MASK_HU]
    preds, _ = run(features, meta[~meta.pair.isin(bad)], "hard")
    table, ablation = summarize(preds)
    table.to_csv(tabs / "table5_sensitivity_hard.csv", index=False)
    ablation.to_csv(tabs / "table5_sensitivity_ablation_hard.csv", index=False)

    print("\n[4/4] Drawing figures ...")
    V.pipeline_figure(figs)
    V.wavelet_figure(rois, meta, figs)
    V.spectrum_figure(rois, meta, figs)
    V.comparison_figure(tables, figs)
    V.confusion_figure(predictions, figs)
    cfg = {k: getattr(C, k) for k in dir(C) if k.isupper()}
    cfg.update(python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__)
    (mets / "run_config.json").write_text(json.dumps(cfg, indent=2))
    print(f"Done. Outputs are in {out}")


if __name__ == "__main__":
    main()
