"""Synthetic data with the LUNA16-DP2D structure, for testing the code only. Its results have no scientific value."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.draw import disk, ellipse, line

rng = np.random.default_rng(0)
root = Path(sys.argv[1])
(root / "slices").mkdir(parents=True, exist_ok=True)
for d in ("lung_mask", "nodule_mask"):
    (root / "masks" / d).mkdir(parents=True, exist_ok=True)
rows = []
for s in range(50):
    for p in (25, 50, 75):
        img = np.full((512, 512), 40, np.float32)
        lung = np.zeros((512, 512), np.uint8)
        for cx in (160, 352):
            rr, cc = ellipse(256, cx, 140, 80); lung[rr, cc] = 1
        img[lung > 0] = -850
        for _ in range(60):
            r, c = rng.integers(140, 370), rng.choice([160, 352]) + rng.integers(-55, 55)
            if rng.random() < 0.5:
                rr, cc = line(r, c, r + rng.integers(-30, 30), c + rng.integers(-30, 30))
                thick = np.zeros(img.shape, bool); thick[rr, cc] = True
                img[ndi.binary_dilation(thick, iterations=int(rng.integers(1, 3))) & (lung > 0)] = 0
            else:
                rr, cc = disk((r, c), rng.integers(2, 7)); img[rr, cc] = -50
        rr, cc = disk((150, 256), 12)          # fake trachea, part of the lung mask
        lung[rr, cc] = 1
        img[rr, cc] = -950
        nod = np.zeros((512, 512), np.uint8)
        if p == 50:
            rr, cc = disk((rng.integers(200, 310), rng.choice([160, 352]) + rng.integers(-30, 30)),
                          rng.integers(4, 10))
            nod[rr, cc] = 1
            img[rr, cc] = -850 if s % 10 == 0 else -20
        img += rng.normal(0, 30, img.shape)
        name = f"syn_scan{s:03d}_p{p}"
        np.save(root / "slices" / f"{name}.npy", img.astype(np.int16))
        np.save(root / "masks" / "lung_mask" / f"{name}_lung_mask.npy", lung)
        np.save(root / "masks" / "nodule_mask" / f"{name}_nodule_mask.npy", nod)
        rows.append(dict(filename=f"{name}.npy", subset="subset0", original_scan=f"scan{s:03d}",
                         percentile=p, slice_index=p,
                         lung_mask_path=f"masks/lung_mask/{name}_lung_mask.npy",
                         nodule_mask_path=f"masks/nodule_mask/{name}_nodule_mask.npy"))
pd.DataFrame(rows).to_csv(root / "metadata.csv", index=False)
