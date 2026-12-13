"""Field-of-view checks: slice number per participant and coverage of a region by the registered data."""
from __future__ import annotations

import warnings

import nibabel as nib
import numpy as np
import pandas as pd


def slice_counts(dwi_paths: dict[str, str]) -> pd.DataFrame:
    """Number of slices along the third image axis (header only), voxel size and volumes per participant."""
    rows = []
    for sub, p in dwi_paths.items():
        h = nib.load(p).header
        shp = h.get_data_shape()
        z = h.get_zooms()
        rows.append(dict(participant_id=sub, n_slices=int(shp[2]), n_volumes=int(shp[3]) if len(shp) > 3 else 1,
                         slice_thickness_mm=float(z[2]), slab_mm=float(shp[2] * z[2])))
    return pd.DataFrame(rows)


def region_coverage(registered, subjects: list[str], region_mask: str, threshold: float = 0.0) -> pd.DataFrame:
    """Fraction of a region (mask in template space, e.g. the cerebellum) in which each participant's registered
    image is above `threshold`.

    `registered` is either a dict {participant: path} of single registered images, or one 4-D file whose volumes
    follow `subjects`. Use the per-participant images that registration wrote (TBSS: FA/<sub>_FA_to_target.nii.gz),
    not TBSS stats/all_FA.nii.gz: TBSS masks all_FA with the voxels present in every participant, so every
    participant then shows the same coverage. Identical values across participants raise a warning."""
    r = np.asarray(nib.load(region_mask).dataobj) > 0
    rows = []
    if isinstance(registered, dict):
        for s in subjects:
            v = np.asarray(nib.load(registered[s]).dataobj)
            if v.shape[:3] != r.shape:
                raise ValueError(f"region mask and {registered[s]} differ in shape")
            rows.append(dict(participant_id=s, region_coverage=float((v[r] > threshold).mean())))
    else:
        img = nib.load(registered)
        if img.shape[3] != len(subjects):
            raise ValueError(f"{registered} has {img.shape[3]} volumes for {len(subjects)} participants")
        if r.shape != img.shape[:3]:
            raise ValueError("region mask and registered images differ in shape")
        data = np.asarray(img.dataobj)  # read once: slicing a .gz file re-reads it
        for i, s in enumerate(subjects):
            rows.append(dict(participant_id=s, region_coverage=float((data[..., i][r] > threshold).mean())))
    out = pd.DataFrame(rows)
    if len(out) > 1 and out.region_coverage.nunique() == 1:
        warnings.warn("region coverage is identical in every participant: the registered images were probably "
                      "masked to a common mask (e.g. TBSS all_FA); use the per-participant registered images")
    return out


def common_mask(registered_4d: str, threshold: float = 0.0) -> np.ndarray:
    """Voxels above `threshold` in every participant (the analysis mask that removes partial coverage)."""
    img = nib.load(registered_4d)
    return (np.asarray(img.dataobj) > threshold).all(axis=3)
