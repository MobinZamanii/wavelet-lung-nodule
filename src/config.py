"""All experiment parameters live here, for reproducibility."""
SEED = 42
ROI_SIZE = 64                  # pixels
HU_MIN, HU_MAX = -1000, 400    # intensity window
DENSE_HU = -400                # dense-tissue threshold (hard-negative candidates)
MIN_NODULE_PIXELS = 9          # smaller nodule-mask components are ignored
MIN_LUNG_PIXELS = 2000         # smaller lung-mask components (trachea, airways) are ignored
CONTEXT_TOL = 0.15             # max lung-fraction difference between a nodule ROI and its hard negative
SUSPICIOUS_MASK_HU = -700      # nodule masks with a lower mean HU lie mostly on air
WAVELETS = ("haar", "db2")
LEVELS = 2
FFT_BANDS = 6
GLCM_LEVELS = 32
GLCM_DISTANCES = (1, 2)
N_FOLDS = 5
N_BOOT = 2000
