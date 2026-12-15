# LUNA16-DiagnosticPreservation-2D (LUNA16-DP2D) v2

## Dataset for Anatomical Attention-Based Compression

### Contents
- **6,216** 2D axial CT slices from 888 LUNA16 scans (subsets 0–9)
- **6,216** lung segmentation masks (`*_lung_mask.npy`)  — binarized from seg-lungs-LUNA16
- **6,216** nodule binary masks (`*_nodule_mask.npy`)    — built from annotations.csv
- `metadata.csv` — slice index, percentile, shape, HU stats per file

### Folder structure
slices/   luna16_<subset>_<seriesUID>_p<percentile>.npy   ← raw HU int16
masks/    <same_stem>_lung_mask.npy                        ← uint8 0/1
<same_stem>_nodule_mask.npy                      ← uint8 0/1
metadata.csv
### Slices extracted at percentiles
`[10, 25, 40, 50, 60, 75, 90]` of each scan's axial depth.
`slice_index = int(round(p / 100.0 * (depth - 1)))`

### Mask labels
| Mask | Values | Source |
|---|---|---|
| `_lung_mask` | 0=background, 1=lung (left+right+trachea) | seg-lungs-LUNA16 |
| `_nodule_mask` | 0=background, 1=nodule voxel | annotations.csv ellipsoid |

### Verified
- Binary check ✅ | Coverage p25–p75: 12–25% ✅ | Nodule hit rate: 3.5% (220/6216) ✅
- Nodule masks confirmed circular, inside lung parenchyma ✅
