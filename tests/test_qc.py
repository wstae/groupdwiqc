import numpy as np
import pandas as pd
import pytest

from groupdwiqc import compare, covariates, labels, orientation


def rot(deg, axis):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def test_rotation_ignores_scale_and_shear():
    m = np.eye(4)
    m[:3, :3] = rot(12, "x") @ np.diag([1.1, 0.9, 1.05])
    tot, pit = orientation.rotation_from_matrix(m)
    assert tot == pytest.approx(12, abs=0.5) and pit == pytest.approx(12, abs=0.5)
    m[:3, :3] = rot(20, "z")
    assert orientation.rotation_from_matrix(m)[0] == pytest.approx(20)


def test_vif_and_se_ratio():
    rng = np.random.default_rng(1)
    g = np.repeat(["A", "B"], 50)
    x = (g == "A") * 1.0 + rng.normal(0, 0.5, 100)
    y = (g == "A") * 1.0 + rng.normal(0, 1, 100)
    df = pd.DataFrame(dict(group=g, x=x, y=y))
    assert covariates.vif_group(df, "group", "A", []) == 1.0
    v = covariates.vif_group(df, "group", "A", ["x"])
    assert v > 1.5
    c = covariates.compare_models(df, ["y"], "group", "A", [], ["x"]).iloc[0]
    assert c.se_ratio == pytest.approx(c.residual_sd_ratio * c.sqrt_vif_ratio, rel=1e-9)


def test_labels_keep_sizes_and_avoid_real_split():
    df = pd.DataFrame(dict(participant_id=[f"s{i}" for i in range(10)], group=["A"] * 5 + ["B"] * 5))
    out = labels.make_labels(df, "group", "A", 50, seed=3)
    real = (df.group == "A").to_numpy(int)
    cols = [c for c in out if c.startswith("r")]
    assert len(cols) == 50 and all(out[c].sum() == 5 for c in cols)
    assert not any((out[c].to_numpy() == real).all() or (out[c].to_numpy() == 1 - real).all() for c in cols)
    assert len({tuple(out[c]) for c in cols}) == 50


def test_empirical_p():
    r = labels.empirical_p(10, np.array([0, 1, 2, 12, np.nan]), passed=np.array([0, 1, 1, 1]))
    assert r["n_labels"] == 4 and r["n_at_least_real"] == 1 and r["empirical_p"] == pytest.approx(2 / 5)
    assert r["share_passing_threshold"] == 0.75


def test_compare_groups_direction():
    df = pd.DataFrame(dict(group=["A"] * 20 + ["B"] * 20, m=list(range(20, 40)) + list(range(20))))
    g = compare.compare_groups(df, "group", ["m"], "A", "B", n_boot=200).iloc[0]
    assert g.median_diff == 20 and g.mannwhitney_P < 1e-6


def test_region_coverage_per_subject(tmp_path):
    import warnings
    import nibabel as nib
    import numpy as np
    from groupdwiqc import acquisition
    m = np.zeros((4, 4, 4), np.uint8); m[:, :, :2] = 1
    nib.save(nib.Nifti1Image(m, np.eye(4)), tmp_path / "m.nii.gz")
    paths = {}
    for s, z in [("a", 4), ("b", 1)]:
        v = np.zeros((4, 4, 4), np.float32); v[:, :, 4 - z:] = 1  # 'b' lacks the lower slices
        nib.save(nib.Nifti1Image(v, np.eye(4)), tmp_path / f"{s}.nii.gz"); paths[s] = str(tmp_path / f"{s}.nii.gz")
    t = acquisition.region_coverage(paths, ["a", "b"], str(tmp_path / "m.nii.gz"))
    assert list(t.region_coverage) == [1.0, 0.0]
    same = {"a": paths["a"], "b": paths["a"]}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        acquisition.region_coverage(same, ["a", "b"], str(tmp_path / "m.nii.gz"))
    assert any("identical" in str(x.message) for x in w)
