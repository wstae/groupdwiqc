"""Group comparison of per-participant QC measures."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def compare_groups(df: pd.DataFrame, group_col: str, measures: list[str], g1: str, g2: str,
                   n_boot: int = 5000, seed: int = 0) -> pd.DataFrame:
    """Median and quartiles per group, median difference (g1 - g2) with a percentile bootstrap CI (resampling within
    each group), Mann-Whitney U (two-sided, asymptotic) and Welch t-test P. One row per measure."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in measures:
        a = pd.to_numeric(df.loc[df[group_col] == g1, m], errors="coerce").dropna().to_numpy(float)
        b = pd.to_numeric(df.loc[df[group_col] == g2, m], errors="coerce").dropna().to_numpy(float)
        if len(a) < 2 or len(b) < 2:
            raise ValueError(f"{m}: fewer than 2 values in a group")
        boot = [np.median(rng.choice(a, len(a))) - np.median(rng.choice(b, len(b))) for _ in range(n_boot)]
        mw = stats.mannwhitneyu(a, b, alternative="two-sided", method="asymptotic")
        rows.append(dict(measure=m, n1=len(a), n2=len(b),
                         g1_median=np.median(a), g1_q1=np.quantile(a, .25), g1_q3=np.quantile(a, .75),
                         g2_median=np.median(b), g2_q1=np.quantile(b, .25), g2_q3=np.quantile(b, .75),
                         g1_mean=a.mean(), g1_sd=a.std(ddof=1), g2_mean=b.mean(), g2_sd=b.std(ddof=1),
                         median_diff=np.median(a) - np.median(b),
                         ci_low=np.quantile(boot, .025), ci_high=np.quantile(boot, .975),
                         mannwhitney_P=mw.pvalue, welch_P=stats.ttest_ind(a, b, equal_var=False).pvalue))
    out = pd.DataFrame(rows)
    out.attrs["groups"] = (g1, g2)
    return out
