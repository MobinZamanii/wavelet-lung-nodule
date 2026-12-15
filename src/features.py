"""Features: wavelet (wav_), Fourier (fft_), GLCM texture (glcm_), the proposed center-focused
shape descriptors (shape_) and the intensity baseline (int_)."""
import numpy as np
import pandas as pd
import pywt
from scipy.stats import kurtosis, skew
from skimage.feature import graycomatrix, graycoprops

from . import config as C


def normalize(roi):
    return (np.clip(roi, C.HU_MIN, C.HU_MAX) - C.HU_MIN) / (C.HU_MAX - C.HU_MIN)


def entropy(energy):
    p = energy.ravel() / (energy.sum() + 1e-12)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def wavelet_features(x):
    f = {}
    for name in C.WAVELETS:
        coeffs = pywt.wavedec2(x, name, level=C.LEVELS, mode="periodization")
        bands = {f"LL{C.LEVELS}": coeffs[0]}
        for i, details in enumerate(coeffs[1:]):
            level = C.LEVELS - i
            for sub, arr in zip(("LH", "HL", "HH"), details):
                bands[f"{sub}{level}"] = arr
        for band, arr in bands.items():
            e = arr ** 2
            f[f"wav_{name}_{band}_energy"] = float(e.mean())
            f[f"wav_{name}_{band}_entropy"] = entropy(e)
    return f


def fft_features(x):
    n = x.shape[0]
    win = np.outer(np.hanning(n), np.hanning(n))
    power = np.abs(np.fft.fftshift(np.fft.fft2((x - x.mean()) * win))) ** 2
    yy, xx = np.indices(x.shape)
    radius = np.hypot(yy - n // 2, xx - n // 2) / (n / 2)
    inside = (radius > 0) & (radius <= 1)
    total = power[inside].sum() + 1e-12
    f = {}
    edges = np.linspace(0, 1, C.FFT_BANDS + 1)
    for i in range(C.FFT_BANDS):
        band = (radius > edges[i]) & (radius <= edges[i + 1])
        f[f"fft_band{i + 1}_ratio"] = float(power[band].sum() / total)
    centroid = (radius[inside] * power[inside]).sum() / total
    f["fft_centroid"] = float(centroid)
    f["fft_spread"] = float(np.sqrt(((radius[inside] - centroid) ** 2 * power[inside]).sum() / total))
    f["fft_entropy"] = entropy(power[inside])
    f["fft_log_total"] = float(np.log(total))
    return f


def glcm_features(x):
    q = np.minimum((x * C.GLCM_LEVELS).astype(np.uint8), C.GLCM_LEVELS - 1)
    m = graycomatrix(q, distances=list(C.GLCM_DISTANCES),
                     angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                     levels=C.GLCM_LEVELS, symmetric=True, normed=True)
    f = {}
    for prop in ("contrast", "energy", "homogeneity"):
        values = graycoprops(m, prop).mean(axis=1)   # average over angles
        for d, v in zip(C.GLCM_DISTANCES, values):
            f[f"glcm_{prop}_d{d}"] = float(v)
    return f


def center(a, size):
    start = (a.shape[0] - size) // 2
    return a[start:start + size, start:start + size]


def spectral_shape(x):
    """Orientation statistics of the power spectrum.

    A compact round structure spreads its energy evenly over all orientations, while an
    elongated one (a vessel) concentrates it along one direction.
    """
    n = x.shape[0]
    win = np.outer(np.hanning(n), np.hanning(n))
    power = np.abs(np.fft.fft2((x - x.mean()) * win)) ** 2
    u, v = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n))
    radius = np.hypot(u, v)
    mask = (radius > 0) & (radius <= 0.5)
    p, u, v, radius = power[mask], u[mask], v[mask], radius[mask]
    p = p / (p.sum() + 1e-12)
    cu, cv = u / radius, v / radius
    juu, jvv, juv = (p * cu * cu).sum(), (p * cv * cv).sum(), (p * cu * cv).sum()
    anisotropy = np.hypot(juu - jvv, 2 * juv) / (juu + jvv + 1e-12)    # 0 round, 1 linear
    angle = np.mod(np.arctan2(v, u), np.pi)
    hist, _ = np.histogram(angle, bins=8, range=(0, np.pi), weights=p)
    return float(anisotropy), entropy(hist)


def shape_features(x):
    f = {}
    for size in (16, 32):
        f[f"shape_anisotropy_{size}"], f[f"shape_orient_entropy_{size}"] = spectral_shape(center(x, size))
    # how strongly wavelet detail energy is concentrated in the center of the ROI
    coeffs = pywt.wavedec2(x, "haar", level=C.LEVELS, mode="periodization")
    for i, details in enumerate(coeffs[1:]):
        level = C.LEVELS - i
        energy = sum(d ** 2 for d in details)
        f[f"shape_center_energy_ratio{level}"] = float(
            center(energy, energy.shape[0] // 2).mean() / (energy.mean() + 1e-12))
    return f


def intensity_features(x):
    c = center(x, x.shape[0] // 2)   # same spatial focus as the shape descriptors (fair baseline)
    return {"int_center_mean": float(c.mean()), "int_center_std": float(c.std()),
            "int_mean": float(x.mean()), "int_std": float(x.std()),
            "int_p10": float(np.percentile(x, 10)), "int_p90": float(np.percentile(x, 90)),
            "int_skew": float(np.nan_to_num(skew(x.ravel()))),
            "int_kurtosis": float(np.nan_to_num(kurtosis(x.ravel())))}


def extract_all(rois):
    rows = []
    for roi in rois:
        x = normalize(roi)
        rows.append({**wavelet_features(x), **fft_features(x),
                     **glcm_features(x), **shape_features(x),
                     **intensity_features(x)})
    return pd.DataFrame(rows)
