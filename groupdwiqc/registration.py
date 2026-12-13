"""Registration checks before voxelwise statistics.

For each participant's registered FA image (e.g. TBSS stats/all_FA): the fraction of template white matter
(template FA > wm_threshold) above z_min with registered FA > fa_threshold, separately for each hemisphere, and the
spatial correlation with the template inside template white matter. A participant fails when the coverage of either
hemisphere is below `fail_below`. Fix the criterion before looking at group results."""
from __future__ import annotations

import nibabel as nib
import numpy as np
import pandas as pd


def registration_qc(registered_4d: str, subjects: list[str], template: str, template_scale: float = 1.0,
                    wm_threshold: float = 0.3, fa_threshold: float = 0.2, z_min: float = 0.0, midline_mm: float = 2.0,
                    fail_below: float = 0.70) -> pd.DataFrame:
    t = nib.load(template)
    tp = np.asarray(t.dataobj, np.float32) * template_scale
    a = t.affine
    img = nib.load(registered_4d)
    if img.shape[:3] != tp.shape:
        raise ValueError("registered images and template differ in shape")
    if img.shape[3] != len(subjects):
        raise ValueError(f"{registered_4d} has {img.shape[3]} volumes for {len(subjects)} participants")
    ii, jj, kk = np.meshgrid(*[np.arange(n) for n in tp.shape], indexing="ij")
    xyz = a[:3, :3] @ np.vstack([ii.ravel(), jj.ravel(), kk.ravel()]) + a[:3, 3:4]
    x = xyz[0].reshape(tp.shape)
    z = xyz[2].reshape(tp.shape)
    wm = tp > wm_threshold
    right = wm & (x > midline_mm) & (z > z_min)
    left = wm & (x < -midline_mm) & (z > z_min)
    wmz = wm & (z > z_min)
    data = np.asarray(img.dataobj, np.float32)  # read once: slicing a .gz file re-reads it
    rows = []
    for i, s in enumerate(subjects):
        v = data[..., i]
        cr = float((v[right] > fa_threshold).mean())
        cl = float((v[left] > fa_threshold).mean())
        rows.append(dict(participant_id=s, coverage_right=cr, coverage_left=cl,
                         template_correlation=float(np.corrcoef(v[wmz], tp[wmz])[0, 1]),
                         fails=bool(min(cr, cl) < fail_below)))
    return pd.DataFrame(rows)
