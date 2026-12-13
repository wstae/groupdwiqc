"""Random group labels for checking a software threshold.

make_labels adds columns r001..rN to a participants table, each a random split with the real group sizes; the real
split, its complement and duplicates are redrawn. Run the analysis with each label column in place of group, with the
settings of the real analysis, and record the result (for example the number of tracts passing FDR).
empirical_p then gives the share of random labels whose result reaches the real one, (count + 1) / (N + 1), with a
Clopper-Pearson CI for the exceedance rate and the share of labels that passed the threshold at all.

This is a diagnostic comparison of the threshold, not a permutation test of the group effect."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def make_labels(df: pd.DataFrame, group_col: str, g1: str, n: int, seed: int = 0, prefix: str = "r") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    real = (df[group_col] == g1).to_numpy(int)
    k = int(real.sum())
    seen = {real.tobytes(), (1 - real).tobytes()}
    cols = {}
    width = max(3, len(str(n)))
    while len(cols) < n:
        lab = np.zeros(len(df), int)
        lab[rng.choice(len(df), k, replace=False)] = 1
        key = lab.tobytes()
        if key in seen or (1 - lab).tobytes() in seen:
            continue
        seen.add(key)
        cols[f"{prefix}{len(cols) + 1:0{width}d}"] = lab
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(cols)], axis=1)


def empirical_p(real: float, random: np.ndarray, passed: np.ndarray | None = None, n_tests: int = 1) -> dict:
    """real: the result with the real labels; random: the same result for each random label (NaN = not finished)."""
    r = np.asarray(random, float)
    r = r[~np.isnan(r)]
    n = len(r)
    if n == 0:
        raise ValueError("no finished random labels")
    c = int((r >= real).sum())
    lo, hi = (stats.beta.ppf(.025, c, n - c + 1) if c else 0.0,
              stats.beta.ppf(.975, c + 1, n - c) if c < n else 1.0)
    p = (c + 1) / (n + 1)
    out = dict(n_labels=n, real=real, n_at_least_real=c, empirical_p=p, p_bonferroni=min(1.0, p * n_tests),
               exceedance_ci_low=lo, exceedance_ci_high=hi, random_max=float(r.max()),
               random_p95=float(np.quantile(r, .95)))
    if passed is not None:
        pa = np.asarray(passed, float)
        pa = pa[~np.isnan(pa)]
        out["share_passing_threshold"] = float(pa.mean())
    return out
