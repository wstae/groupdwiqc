"""Command line: groupdwiqc run --config qc.json --out DIR

The config is a JSON file. Paths may contain {sub} for the participant ID. Sections that are missing are skipped.

{
  "participants": "participants.tsv",           # tab-separated, with participant_id and the group column
  "group_col": "group", "g1": "FM", "g2": "HC",
  "dwi": "/data/{sub}/{sub}_dwi.nii.gz",          # acquisition: slices
  "bval": "/data/{sub}/{sub}_dwi.bval",
  "eddy_prefix": "/eddy/{sub}/eddy",              # quality: eddy outputs
  "eddy_data": "/eddy/{sub}/eddy.nii.gz", "fa": "/eddy/{sub}/dti_FA.nii.gz", "brain_mask": "/eddy/{sub}/b0_brain_mask.nii.gz",
  "registered_fa": "/tbss/stats/all_FA.nii.gz",   # registration and region coverage (volumes in participant order)
  "registered_order": ["sub-01", "..."],          # optional; default: participants sorted by ID
  "template": "/usr/local/fsl/data/standard/FMRIB58_FA_1mm.nii.gz", "template_scale": 0.0001,
  "region_masks": {"cerebellum": "cerebellum_mask_1mm.nii.gz"},
  "registered_each": "/tbss/FA/{sub}_FA_to_target.nii.gz",  # region coverage: per-participant registered images
                                                  # (TBSS all_FA is masked to voxels common to all participants)
  "affine": "/tbss/FA/{sub}_FA_to_target.mat",    # orientation
  "covariates": {"base": ["age", "motion"], "added": ["cesd", "trait"], "measures": []}
}

Outputs in DIR: qc_participants.csv (one row per participant; keep it with the individual data, it is not for
sharing), qc_groups.csv (group comparison of every measure), qc_covariates.csv and qc_report.md."""
from __future__ import annotations

import argparse
import json
import os

import pandas as pd

from . import acquisition, compare, covariates, orientation, quality, registration


def _paths(t: str, subs: list[str]) -> dict[str, str]:
    return {s: t.format(sub=s) for s in subs}


def run(cfg: dict, out: str) -> dict[str, pd.DataFrame]:
    os.makedirs(out, exist_ok=True)
    p = pd.read_csv(cfg["participants"], sep="\t", dtype={"participant_id": str})
    gc, g1, g2 = cfg["group_col"], cfg["g1"], cfg["g2"]
    p = p[p[gc].isin([g1, g2])].reset_index(drop=True)
    subs = list(p.participant_id)
    tabs = []
    if "dwi" in cfg:
        tabs.append(acquisition.slice_counts(_paths(cfg["dwi"], subs)))
    if "eddy_prefix" in cfg:
        tabs.append(quality.eddy_summary(_paths(cfg["eddy_prefix"], subs), _paths(cfg["bval"], subs)))
    if "eddy_data" in cfg:
        tabs.append(quality.tsnr_b0(_paths(cfg["eddy_data"], subs), _paths(cfg["bval"], subs),
                                    _paths(cfg["fa"], subs), _paths(cfg["brain_mask"], subs)))
    order = cfg.get("registered_order") or sorted(subs)
    if "registered_fa" in cfg and "template" in cfg:
        tabs.append(registration.registration_qc(cfg["registered_fa"], order, cfg["template"],
                                                 cfg.get("template_scale", 1.0)))
    for name, mask in cfg.get("region_masks", {}).items():
        src = _paths(cfg["registered_each"], subs) if "registered_each" in cfg else cfg["registered_fa"]
        t = acquisition.region_coverage(src, order, mask)
        tabs.append(t.rename(columns={"region_coverage": f"coverage_{name}"}))
    if "affine" in cfg:
        tabs.append(orientation.rotations(_paths(cfg["affine"], subs)))
    q = p[["participant_id", gc]].copy()
    for t in tabs:
        q = q.merge(t, on="participant_id", how="left")
    q.to_csv(os.path.join(out, "qc_participants.csv"), index=False)
    meas = [c for c in q.columns if c not in ("participant_id", gc) and pd.api.types.is_numeric_dtype(q[c])]
    g = compare.compare_groups(q, gc, meas, g1, g2)
    g.to_csv(os.path.join(out, "qc_groups.csv"), index=False)
    res = {"participants": q, "groups": g}
    cv = cfg.get("covariates")
    if cv:
        d = p.merge(q.drop(columns=[gc]), on="participant_id")
        m = cv.get("measures") or []
        c = covariates.compare_models(d, m, gc, g1, cv.get("base", []), cv.get("added", [])) if m else pd.DataFrame()
        overlap = pd.DataFrame([dict(model="+".join(cv.get("base", [])) or "none",
                                     vif_group=covariates.vif_group(d, gc, g1, cv.get("base", []))),
                                dict(model="+".join(cv.get("base", []) + cv.get("added", [])),
                                     vif_group=covariates.vif_group(d, gc, g1, cv.get("base", []) + cv.get("added", [])))])
        overlap.to_csv(os.path.join(out, "qc_covariate_overlap.csv"), index=False)
        if len(c):
            c.to_csv(os.path.join(out, "qc_covariates.csv"), index=False)
        res.update(overlap=overlap, covariates=c)
    with open(os.path.join(out, "qc_report.md"), "w") as f:
        f.write(f"# Group QC report\n\nGroups: {g1} (n = {(p[gc] == g1).sum()}) vs {g2} (n = {(p[gc] == g2).sum()})\n\n")
        f.write("Medians [quartiles]; median difference with bootstrap 95% CI; Mann-Whitney P.\n\n")
        f.write("| Measure | " + g1 + " | " + g2 + " | Difference (95% CI) | P |\n|---|---|---|---|---|\n")
        for r in g.itertuples():
            f.write(f"| {r.measure} | {r.g1_median:.3g} [{r.g1_q1:.3g}, {r.g1_q3:.3g}] | {r.g2_median:.3g} "
                    f"[{r.g2_q1:.3g}, {r.g2_q3:.3g}] | {r.median_diff:.3g} ({r.ci_low:.3g}, {r.ci_high:.3g}) | "
                    f"{r.mannwhitney_P:.3g} |\n")
        if "fails" in q:
            f.write(f"\nRegistration failures (coverage below criterion): {int(q.fails.sum())}\n")
        if "overlap" in res:
            f.write("\nVariance-inflation factor of the group indicator:\n\n")
            for r in res["overlap"].itertuples():
                f.write(f"- {r.model}: {r.vif_group:.2f} (SE of the group effect x {r.vif_group ** 0.5:.2f})\n")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="groupdwiqc", description="Group QC checks for diffusion MRI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the checks named in a JSON config")
    r.add_argument("--config", required=True)
    r.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        with open(a.config) as f:
            run(json.load(f), a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
