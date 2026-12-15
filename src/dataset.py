"""LUNA16-DP2D reader. The folder layout does not matter: files are located by name."""
from pathlib import Path
import numpy as np
import pandas as pd


class DP2D:
    def __init__(self, root):
        root = Path(root)
        meta = sorted(root.rglob("metadata.csv"))
        if not meta:
            raise FileNotFoundError(f"metadata.csv not found under {root}")
        self.meta = pd.read_csv(meta[0])
        self.files = {p.name: p for p in root.rglob("*.npy")}
        need = [self.meta.filename,
                self.meta.lung_mask_path.map(lambda s: Path(s).name),
                self.meta.nodule_mask_path.map(lambda s: Path(s).name)]
        missing = [n for col in need for n in col if n not in self.files]
        if missing:
            raise FileNotFoundError(f"{len(missing)} .npy files are missing, e.g. {missing[0]}")

    def _load(self, path):
        return np.load(self.files[Path(path).name])

    def image(self, row):
        return self._load(row.filename).astype(np.float32)

    def lung(self, row):
        return self._load(row.lung_mask_path) > 0

    def nodule(self, row):
        return self._load(row.nodule_mask_path) > 0
