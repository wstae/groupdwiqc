"""Overlap of covariates with group, and the adjusted group effect with its standard error.

Adding a covariate that overlaps with group inflates the standard error of the group coefficient by sqrt(VIF) even
when the effect size is unchanged, so a loss of significance alone does not show that the difference is absent.
adjusted_effect reports, for a measure, the group coefficient, its SE, d = beta / residual SD and the VIF of the group
column, in each model; compare_models puts two models side by side."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def _design(df: pd.DataFrame, group_col: str, g1: str, covars: list[str]) -> np.ndarray:
    cols = [(df[group_col] == g1).to_numpy(float), np.ones(len(df))]
    for c in covars:
        v = pd.to_numeric(df[c], errors="raise").to_numpy(float)
        if np.isnan(v).any():
            raise ValueError(f"covariate {c} has missing values")
        cols.append(v)
    return np.column_stack(cols)


def vif_group(df: pd.DataFrame, group_col: str, g1: str, covars: list[str]) -> float:
    """Variance-inflation factor of the group indicator given the covariates (1 / (1 - R^2))."""
    if not covars:
        return 1.0
    x = _design(df, group_col, g1, covars)
    g, z = x[:, 0], x[:, 1:]
    fit = z @ np.linalg.lstsq(z, g, rcond=None)[0]
    r2 = 1 - ((g - fit) ** 2).sum() / ((g - g.mean()) ** 2).sum()
    return float(1 / (1 - r2))


def adjusted_effect(df: pd.DataFrame, y: str, group_col: str, g1: str, covars: list[str]) -> dict:
    x = _design(df, group_col, g1, covars)
    v = pd.to_numeric(df[y], errors="raise").to_numpy(float)
    n, k = x.shape
    xtxi = np.linalg.inv(x.T @ x)
    b = xtxi @ x.T @ v
    r = v - x @ b
    dof = n - k
    s = np.sqrt((r ** 2).sum() / dof)
    se = s * np.sqrt(xtxi[0, 0])
    t = b[0] / se
    return dict(measure=y, covariates="+".join(covars) or "none", beta=b[0], se=se, t=t,
                p=2 * stats.t.sf(abs(t), dof), residual_sd=s, d=b[0] / s,
                vif_group=vif_group(df, group_col, g1, covars), dof=dof)


def compare_models(df: pd.DataFrame, measures: list[str], group_col: str, g1: str, base: list[str],
                   added: list[str]) -> pd.DataFrame:
    """Each measure in the base model and with `added` covariates: ratios of beta, SE, residual SD and sqrt(VIF)."""
    rows = []
    for m in measures:
        a = adjusted_effect(df, m, group_col, g1, base)
        b = adjusted_effect(df, m, group_col, g1, base + added)
        rows.append(dict(measure=m, beta_base=a["beta"], se_base=a["se"], p_base=a["p"], d_base=a["d"],
                         beta_added=b["beta"], se_added=b["se"], p_added=b["p"], d_added=b["d"],
                         beta_ratio=b["beta"] / a["beta"] if a["beta"] else np.nan, se_ratio=b["se"] / a["se"],
                         residual_sd_ratio=b["residual_sd"] / a["residual_sd"],
                         sqrt_vif_ratio=np.sqrt(b["vif_group"] / a["vif_group"]),
                         vif_base=a["vif_group"], vif_added=b["vif_group"]))
    return pd.DataFrame(rows)
