# Wavelet-Lung

Discriminating pulmonary-nodule ROIs from lung tissue in CT slices using wavelet, Fourier
and GLCM texture features with classical machine learning (no GPU).

## Questions
1. Is the fusion of wavelet, spectral and texture features better than each group alone?
2. How much better are these features than simple intensity statistics?
3. How strongly does the choice of negative samples affect the reported performance?
4. Do center-focused shape descriptors (spectral anisotropy, orientation entropy, central wavelet
   energy concentration) improve nodule-versus-vessel discrimination?

## Data
[LUNA16-DP2D](https://zenodo.org/records/20314843): download `luna16-dp2d.zip` (1.8 GB) and
`metadata.csv`, and extract/copy both into `data/raw/`. The data is not part of this repository.

## Usage
Python 3.13 is recommended (some dependencies may lack prebuilt packages for newer versions).

    pip install -r requirements.txt
    python run_all.py --data data/raw --check-only   # data quality check
    python run_all.py --data data/raw                # full experiment

On Windows with several Python versions, replace `python` with `py -3.13`.

## Method
- **ROIs:** 64x64 pixels. For each nodule, two negatives from the same scan:
  *hard* (dense structure matched on size and on the lung fraction of the ROI) and
  *easy* (random point inside the lung). Small lung-mask components (trachea) are ignored.
- **Features:** DWT energy/entropy (Haar, db2, 2 levels), radial FFT descriptors, GLCM
  contrast/energy/homogeneity; center-focused shape descriptors;
  intensity statistics as a baseline.
- **Models:** RBF SVM and Random Forest.
- **Validation:** nested cross-validation grouped by scan (5 outer, 3 inner folds).
- **Statistics:** scan-level bootstrap 95% CI, Holm-corrected AUC comparisons, and a sensitivity
  analysis without nodule masks that lie mostly on air.

## Implementation
| Module | Responsibility |
|---|---|
| `src/config.py` | every parameter of the experiment (single source of truth) |
| `src/dataset.py` | locates and loads slices and masks by file name |
| `src/roi_extraction.py` | nodule ROIs, matched hard and random negatives, trachea removal |
| `src/features.py` | wavelet, FFT, GLCM, proposed shape descriptors, intensity baseline |
| `src/train.py` | nested scan-grouped cross-validation; scaling, selection and tuning inside the folds |
| `src/evaluate.py` | vectorized cluster bootstrap, per-fold AUC, Holm-corrected comparisons |
| `src/visualization.py` | all figures |
| `run_all.py` | end-to-end entry point; writes tables, figures and the run configuration |
| `tests/` | unit tests and a synthetic dataset generator |

Design choices: fixed random seed; every experiment reuses identical folds; an assertion checks
that no scan appears in both the training and test part of any fold; software versions are saved
in `results/metrics/run_config.json`.

Run the unit tests with `python -m pytest tests`.

## Outputs (`results/`)
| File | Content |
|---|---|
| `tables/table1_dataset.csv` | dataset and ROI summary |
| `tables/table2_features.csv` | extracted features |
| `tables/table3_results_*.csv` | performance per feature group and model |
| `tables/table4_ablation_*.csv` | fusion versus single groups and baseline |
| `tables/table5_sensitivity_*.csv` | results without suspicious masks |
| `figures/` | ROI examples, pipeline, wavelet, spectra, comparison, confusion, errors |

## Limitations
Nodule masks are ellipsoid projections from annotation coordinates, not pixel-level ground truth.
Nodule locations are given, so this is not a detection system. Pixel spacing is not available.
The split is by scan, there is no external validation, and no malignancy claim is made.

## Code test (synthetic data)
    python tests/make_synthetic.py syn
    python run_all.py --data syn --out results_test

## License
MIT, see `LICENSE`.
