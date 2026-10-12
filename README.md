# Oxygen peaks in Argo profiles

We used 211,307 Argo profiles from 2002–2023 to examine how often oxygen peaks
occur in submesoscale coherent vortices (SCVs) and where they lie relative to the
vortex core.

This is the analysis code for *Contrasting subsurface oxygen signatures of
submesoscale coherent vortices in the global ocean* by Jie Ji, Dujuan Kang,
Yuntao Zhou and Xiangyue Zhan.

## Reproduce Table S1

The matched odds ratios and their confidence intervals require just one input file.
Extract `Argo_SCV_profiles.zip` from the study data archive into a directory named
`profiles` alongside this repository. Run these commands from the repository root.

```bash
conda env create -f environment.yml
conda activate argo-meta-scv
python papers/argo_meta_scv/run_scv_matched_effects.py --cohort ../profiles/analysis/cohort.parquet
```

Open `plot_outputs/do/global_ocean/scv_matched_effects/scv_matched_effects.csv`.
In the global comparison at ΔDO ≥ 35 µmol kg⁻¹, 29 of 180 SCV profiles and
20 of 413 controls meet the threshold. The matched odds ratio is 6.90.

## Reproduce the figures and tables

Use the same Conda environment. Set the input paths in [config/paths.yml](config/paths.yml).
Relative paths start at the repository root. The [data guide](data/README.md) lists the files
needed for the full analysis, including the [SCV catalog (Bianchi et al., 2021)](https://doi.org/10.26008/1912/bco-dmo.836648.1).

Start with an empty output directory. If you already ran the Table S1 example, use
a separate `plots_output` directory or add `--overwrite` to `run_pipeline.py` to replace
the matched estimates. Run `python papers/argo_meta_scv/run_pipeline.py --help` to
list individual steps.

If you have the annual Argo files and the original META and GLORYS products, prepare
the daily eddy centers, mean surface eddy kinetic energy (EKE) and surface velocities once.

```bash
python papers/argo_meta_scv/run_pipeline.py --steps meta eke surface_uv
```

With those inputs in place, run the analysis and draw the figures.

```bash
python papers/argo_meta_scv/run_pipeline.py
python papers/argo_meta_scv/make_figures.py
```

The analysis writes intermediate tables under `plot_outputs/`.
The figures, source tables and Data S1 are in `paper_package/`. The paper figures
use Matplotlib 3.8.4 and Liberation Sans 2.

## What the figures show

**Fig. 1 — Oxygen peaks and eddies.** We search for local oxygen maxima at
300–1,000 m. ΔDO is the height of a peak above a line joining the lowest oxygen
observations within 100 m on either side. We count each profile once for each
threshold its strongest peak reaches (20, 35 or 50 µmol kg⁻¹).

We divide the distance to each same-day META eddy center by its effective radius
and select the smallest ratio up to 1.2. We match SCV catalog entries to
Argo profiles by float ID, date and position. Of the
227 eligible SCV profiles, 180 have environmentally matched controls.
Matching accounts for basin, location, month, year, mean EKE and depth coverage.
The [matching settings](config/processing.yml) give the tolerances.

**Fig. 2 — Oxygen at the core and at the peak.** We compare oxygen at the core
with oxygen in matched profiles at the same density. We could estimate core
density in 179 matched sets. For the 56 matched SCV profiles with a peak of
ΔDO ≥ 20 µmol kg⁻¹, we repeat this comparison at the peak density.
The four examples show peaks inside, above and below the lens.

**Fig. 3 — Water properties and surface matches.** We compare observed differences
in apparent oxygen utilization (AOU) with estimates from World Ocean Atlas 2023.
The map shows where late-winter surface waters resemble the cores in temperature
and salinity.

## Code

| Task | Source |
|---|---|
| Detect oxygen peaks | [detection.py](oxygen/core/detection.py) |
| Associate profiles with surface eddies and estimate local EKE | [meta.py](oxygen/argo/meta.py), [local_eke.py](oxygen/argo/local_eke.py) |
| Identify catalog matches and select controls | [identity.py](oxygen/argo/scv/identity.py), [matched_control.py](oxygen/argo/scv/matched_control.py) |
| Estimate matched odds ratios and core oxygen contrasts | [effects.py](oxygen/argo/scv/effects.py) |
| Classify oxygen profiles and find water-mass analogs | [oxygen_structure.py](oxygen/argo/scv/oxygen_structure.py), [watermass.py](oxygen/argo/scv/watermass.py) |
| Draw figures and export tables | [figures/](oxygen/argo/figures/) |

Analysis settings are in [processing.yml](config/processing.yml). Run the tests with
`python -m unittest discover -s tests`.
