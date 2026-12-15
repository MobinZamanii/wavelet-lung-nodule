"""
ROI extraction.
  pos  : nodule (center of each connected component of the nodule mask)
  easy : random point inside the lung (the naive design)
  hard : dense structure with a size similar to the nodule and a similar amount
         of lung around it, from the same scan (mostly vessels)
Every negative comes from the same scan as its positive (matched design).
"""
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.morphology import disk

from . import config as C

HALF = C.ROI_SIZE // 2


def crop(img, r, c):
    padded = np.pad(img, HALF, mode="constant", constant_values=C.HU_MIN)
    return padded[r:r + C.ROI_SIZE, c:c + C.ROI_SIZE].copy()


def remove_airways(lung):
    """The binarized lung mask also contains the trachea; drop small components."""
    lab, _ = ndi.label(lung)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return (sizes >= C.MIN_LUNG_PIXELS)[lab]


def lung_region(lung):
    """Fill holes so that nodules and vessels touching the lung wall are kept."""
    closed = ndi.binary_closing(np.pad(lung, 10), structure=disk(7))[10:-10, 10:-10]
    return ndi.binary_fill_holes(closed)


def components(mask, min_pixels):
    """(row, col, area) per component; the point is the component pixel nearest its centroid."""
    lab, n = ndi.label(mask)
    out = []
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        rr, cc = np.nonzero(lab[sl] == i)
        if len(rr) >= min_pixels:
            k = np.argmin((rr - rr.mean()) ** 2 + (cc - cc.mean()) ** 2)
            out.append((int(rr[k]) + sl[0].start, int(cc[k]) + sl[1].start, len(rr)))
    return out


def context_fraction(region, r, c):
    """Fraction of the ROI that lies inside the lung region."""
    return float((crop(region.astype(np.float32), r, c) > 0).mean())


def hard_candidates(img, lung, nodule):
    """Return (row, col, area, lung_fraction) for every dense structure."""
    region = lung_region(remove_airways(lung))
    far = ~ndi.binary_dilation(nodule, iterations=HALF) if nodule.any() else np.ones_like(nodule)
    dense = (img > C.DENSE_HU) & region
    dense = ndi.binary_opening(dense, structure=disk(1))
    return [(r, c, a, context_fraction(region, r, c))
            for r, c, a in components(dense, C.MIN_NODULE_PIXELS) if far[r, c]]


def easy_candidate(lung, nodule, rng):
    far = ~ndi.binary_dilation(nodule, iterations=HALF) if nodule.any() else True
    rr, cc = np.nonzero(lung & far)
    if len(rr) == 0:
        return None
    k = rng.integers(len(rr))
    return int(rr[k]), int(cc[k])


def build_rois(ds):
    rng = np.random.default_rng(C.SEED)
    rois, rows, qc = [], [], []

    def add(img, r, c, kind, row, area, pair, frac, mask_hu=np.nan):
        rois.append(crop(img, r, c))
        rows.append(dict(kind=kind, scan=row.original_scan, file=row.filename, row=r, col=c,
                         area=area, pair=pair, lung_fraction=frac, mask_mean_hu=mask_hu,
                         center_hu=float(img[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2].mean())))

    pair = 0
    for scan, group in ds.meta.groupby("original_scan", sort=True):
        positives = []
        for row in group.itertuples():
            nodule = ds.nodule(row)
            if not nodule.any():
                continue
            img = ds.image(row)
            region = lung_region(remove_airways(ds.lung(row)))
            for r, c, area in components(nodule, C.MIN_NODULE_PIXELS):
                comp = crop(nodule.astype(np.float32), r, c) > 0
                mask_hu = float(crop(img, r, c)[comp].mean())
                qc.append(dict(scan=scan, file=row.filename, row=r, col=c, area=area,
                               mean_hu_in_mask=mask_hu))
                positives.append((row, img, r, c, area, context_fraction(region, r, c), mask_hu))
        if not positives:
            continue

        # hard-negative candidates from every slice of this scan
        cands, cache = [], {}
        for row in group.itertuples():
            img, lung, nodule = ds.image(row), ds.lung(row), ds.nodule(row)
            cache[row.filename] = (img, lung, nodule)
            cands += [(row, *x) for x in hard_candidates(img, lung, nodule)]

        used = []
        for row, img, r, c, area, frac, mask_hu in positives:
            def free(x):
                return all(x[0].filename != u[0] or max(abs(x[1] - u[1]), abs(x[2] - u[2])) >= HALF
                           for u in used)
            # matched on size (half to double the nodule area) and on lung context
            ok = [x for x in cands if 0.5 * area <= x[3] <= 2 * area
                  and abs(x[4] - frac) <= C.CONTEXT_TOL and free(x)]
            if not ok:
                continue
            same = [x for x in ok if x[0].filename == row.filename]
            pool = same or ok
            hrow, hr, hc, harea, hfrac = pool[rng.integers(len(pool))]
            _, lung, nodule = cache[row.filename]
            lung = remove_airways(lung)
            easy = easy_candidate(lung, nodule, rng)
            if easy is None:
                continue
            used.append((hrow.filename, hr, hc))
            add(img, r, c, "pos", row, area, pair, frac, mask_hu)
            add(cache[hrow.filename][0], hr, hc, "hard", hrow, harea, pair, hfrac)
            add(img, *easy, "easy", row, 0, pair, context_fraction(lung_region(lung), *easy))
            pair += 1

    if not rois:
        raise RuntimeError("No positive ROI could be built; check the nodule masks")
    return np.stack(rois), pd.DataFrame(rows), pd.DataFrame(qc)
