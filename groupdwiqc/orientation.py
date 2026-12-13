"""Head orientation from an affine registration to a template.

The rotation is the orthogonal factor of the polar decomposition of the 3 x 3 linear part (R = U V^T from its SVD),
so scaling and shear do not enter it. Total rotation = angle of R; pitch = rotation about the left-right axis.
The value reflects head position, brain shape and residual registration error together; it is not a measurement of
head position in the scanner."""
from __future__ import annotations

import numpy as np
import pandas as pd


def rotation_from_matrix(m: np.ndarray) -> tuple[float, float]:
    m = np.asarray(m, float)[:3, :3]
    u, _, vt = np.linalg.svd(m)
    r = u @ vt
    if np.linalg.det(r) < 0:
        raise ValueError("affine contains a reflection")
    total = np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1)))
    pitch = np.degrees(np.arctan2(r[2, 1], r[2, 2]))
    return float(total), float(pitch)


def rotations(matrix_paths: dict[str, str]) -> pd.DataFrame:
    """FSL FLIRT .mat files (4 x 4, plain text), one per participant."""
    rows = []
    for s, p in matrix_paths.items():
        tot, pit = rotation_from_matrix(np.loadtxt(p))
        rows.append(dict(participant_id=s, rotation_total_deg=tot, pitch_deg=pit))
    return pd.DataFrame(rows)
