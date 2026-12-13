"""groupdwiqc: quality-control checks for group comparisons of diffusion MRI.

Each module matches one row of the checklist in Table 5 of the accompanying paper:

- acquisition: field-of-view coverage and slice number by participant
- registration: coverage of template white matter and similarity to the template after registration
- orientation: head rotation (total angle, pitch) from an affine registration to a template
- quality: eddy outlier replacement, motion and b = 0 temporal SNR
- covariates: overlap of covariates with group, and the size and standard error of an adjusted group effect
- labels: random group labels for checking a software threshold, and the empirical P of the real result
- compare: group comparison of any per-participant QC measure

Functions take file paths or arrays and return pandas DataFrames; nothing is written unless an output path is given.
"""
__version__ = "0.1.0"
