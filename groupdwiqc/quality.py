"""Image-quality measures from FSL eddy outputs and the corrected data.

eddy_summary reads, per participant, <prefix>.eddy_movement_rms or .eddy_restricted_movement_rms (absolute and
relative displacement per volume) and <prefix>.eddy_outlier_map (volumes x slices, 1 = replaced). Motion is the mean
over volumes; outliers are the percentage of diffusion-weighted slices and volumes with any replaced slice.

tsnr_b0: temporal SNR of the b = 0 volumes in white matter (FA > fa_threshold inside the brain mask): the median
over voxels of mean / SD across the b = 0 volumes. With few b = 0 volumes the estimate is noisy."""
from __future__ import annotations

import nibabel as nib
import numpy as np
import pandas as pd

B0_MAX = 50.0


def eddy_summary(prefixes: dict[str, str], bvals: dict[str, str], restricted: bool = True) -> pd.DataFrame:
    rows = []
    for s, pre in prefixes.items():
        mv = np.loadtxt(pre + (".eddy_restricted_movement_rms" if restricted else ".eddy_movement_rms"), ndmin=2)
        b = np.loadtxt(bvals[s], ndmin=1)
        om = np.loadtxt(pre + ".eddy_outlier_map", skiprows=1, ndmin=2)
        if om.shape[0] != len(b):
            raise ValueError(f"{s}: outlier map has {om.shape[0]} rows for {len(b)} volumes")
        dw = b > B0_MAX
        rows.append(dict(participant_id=s, abs_motion_mm=float(mv[:, 0].mean()), rel_motion_mm=float(mv[:, 1].mean()),
                         outlier_pct_slices=float(100 * om[dw].mean()),
                         outlier_pct_volumes=float(100 * (om[dw].sum(1) > 0).mean())))
    return pd.DataFrame(rows)


def tsnr_b0(data: dict[str, str], bvals: dict[str, str], fa: dict[str, str], brain_mask: dict[str, str],
            fa_threshold: float = 0.3) -> pd.DataFrame:
    rows = []
    for s in data:
        b = np.loadtxt(bvals[s], ndmin=1)
        if (b <= B0_MAX).sum() < 2:
            raise ValueError(f"{s}: fewer than 2 b = 0 volumes")
        m = (np.asarray(nib.load(brain_mask[s]).dataobj) > 0) & (np.asarray(nib.load(fa[s]).dataobj) > fa_threshold)
        d = np.asarray(nib.load(data[s]).dataobj, np.float32)
        b0 = d[..., b <= B0_MAX][m]
        dw = d[..., b > B0_MAX][m]
        rows.append(dict(participant_id=s, wm_voxels=int(m.sum()),
                         tsnr_b0=float(np.median(b0.mean(1) / np.maximum(b0.std(1, ddof=1), 1e-6))),
                         dw_over_b0=float(np.median(dw.mean(1) / np.maximum(b0.mean(1), 1e-6)))))
    return pd.DataFrame(rows)
