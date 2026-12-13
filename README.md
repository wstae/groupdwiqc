# groupdwiqc

Quality-control checks for **group comparisons of diffusion MRI**.

A group difference in diffusion measures can arise from how the groups were scanned and processed rather than
from the brain. `groupdwiqc` tests, by group, the factors that changed the conclusions in a re-analysis of an
open fibromyalgia diffusion dataset (OpenNeuro ds001928): field-of-view coverage, registration, head
orientation, image quality, overlap of covariates with group, and the behaviour of software thresholds under
random group labels. Each module corresponds to one row of the quality-control checklist (Table 5) of the
accompanying article.

| Module | Check | Output per participant |
|---|---|---|
| `acquisition` | slice number, slab extent, coverage of a region (e.g. cerebellum) | `n_slices`, `slab_mm`, `coverage_<region>` |
| `registration` | coverage of template white matter (left, right) and correlation with the template | `coverage_right`, `coverage_left`, `template_correlation`, `fails` |
| `orientation` | head rotation from the affine to the template (polar decomposition) | `rotation_total_deg`, `pitch_deg` |
| `quality` | eddy restricted motion, outlier replacement, b = 0 temporal SNR | `abs_motion_mm`, `rel_motion_mm`, `outlier_pct_*`, `tsnr_b0` |
| `covariates` | variance inflation of the group term, adjusted d, and how much of a change in SE comes from covariate overlap | `qc_covariate_overlap.csv`, `qc_covariates.csv` |
| `labels` | random group labels for checking a software threshold; empirical P with Clopper–Pearson interval | label table |
| `compare` | group comparison of any QC measure (median, bootstrap CI, Mann–Whitney, Welch) | `qc_groups.csv` |

## Install

Python ≥ 3.10.

```bash
git clone https://github.com/wstae/groupdwiqc.git
cd groupdwiqc
pip install .            # or: pip install ".[test]" && pytest
```

`groupdwiqc` reads outputs of standard pipelines (FSL `eddy`, `dtifit`, TBSS/FLIRT); it does not run them.

## Use

```bash
groupdwiqc run --config examples/qc_config.json --out qc_out
```

Paths in the configuration may contain `{sub}` for the participant ID. Sections that are missing are skipped.
Outputs:

- `qc_groups.csv` and `qc_report.md`: group comparison of every measure (aggregate; can be shared)
- `qc_covariate_overlap.csv`, `qc_covariates.csv`: covariate overlap and adjusted effects
- `qc_participants.csv`: one row per participant. **This file is individual-level data: keep it with the
  imaging data and do not share or commit it.**

Functions can also be called directly, for example:

```python
from groupdwiqc import orientation, covariates
rot = orientation.rotations({"sub-01": "tbss/FA/sub-01_FA_to_target.mat"})
vif = covariates.vif_group(df, "group", "FM", ["age", "motion", "cesd"])
```

Notes:

- For region coverage, use the per-participant registered images (TBSS `FA/<sub>_FA_to_target.nii.gz`),
  not `stats/all_FA.nii.gz`: TBSS masks `all_FA` to voxels present in every participant, so all participants
  would show the same coverage. The package warns when every value is identical.
- The thresholds (FA > 0.2, template white matter > 0.3, template correlation < 0.70 as a failure) are defaults
  and can be changed.

## Validation

On ds001928 (20 patients, 20 controls) the package reproduced the quality-control values reported in the
article (slice number, motion, outlier replacement, tSNR, registration coverage and template correlation, head
rotation and pitch, covariate overlap). The tests in `tests/` use synthetic data only. No imaging or participant
data are included in this repository.

## Citation

If you use `groupdwiqc`, please cite this repository and the accompanying article (full reference to be added on
publication).

## License

Free for **non-commercial academic research and teaching** only; commercial use requires written permission.
Research tool, not for clinical use. See [LICENSE](LICENSE).
