# Data for the Argo analysis

The paths below refer to entries in [config/paths.yml](../config/paths.yml).
To reproduce Table S1 alone, use the [matched cohort](../README.md#reproduce-table-s1).

## Argo profiles

Extract `Argo_data.zip` at the repository root. The default `argo_parquet` path
points to `Argo_data/`, which contains `Argo2002.parquet` through `Argo2023.parquet`.
These files come from a historical
compilation supplied through a research collaboration. The [Argo GDAC](https://doi.org/10.17882/42182)
provides the underlying float observations. Adjusted values and quality flags can
differ between releases.

Each row represents one depth level. The reader uses 14 columns.

| Fields | Meaning |
|---|---|
| `Year`, `Month`, `Day`, `Longitude`, `Latitude` | Observation date and position |
| `Platform_number`, `Profile_number` | WMO float ID and cast ID within the compilation |
| `Depth` | Depth in meters, positive downward |
| `Temp_Adjusted`, `PSAL_Adjusted`, `DOXY_Adjusted` | Temperature (°C), practical salinity and dissolved oxygen (µmol kg⁻¹) |
| `Temp_Adjusted_Flag`, `PSAL_Adjusted_Flag`, `DOXY_Adjusted_Flag` | Quality flag for each adjusted measurement |

If you start from the complete tab-delimited compilation, set `argo_txt_input`
and run `python papers/argo_meta_scv/run_pipeline.py --steps argo` before the
other steps. The converter sorts distinct WMO and cycle pairs across all years
to assign cast IDs. Converting a subset can change the IDs used for case selection
and profile exclusions.

## SCV catalog

Download `SCVs.csv` from [BCO-DMO dataset 836648, version 1](https://www.bco-dmo.org/dataset/836648)
([Bianchi et al., 2021](https://doi.org/10.26008/1912/bco-dmo.836648.1)).
The repository does not include the catalog. Place the file at
`data/mccoy2020_scv/SCVs.csv` or set `mccoy_scv_csv` to its location.

The code matches each catalog entry to a unique cast by WMO float ID, UTC day
and position rounded to catalog precision. It uses the catalog's core pressure,
lens boundaries and minty or spicy classification.

For comparisons at core density, the temperature and salinity measurements bracketing
the core must both have QC flags 1 or 2. We adapted the spacing criteria in
[McCoy et al. (2020), section 2.1](https://doi.org/10.1016/j.pocean.2020.102452)
and [ArgoSCVs v1.3](https://doi.org/10.5281/zenodo.4037179) to this pair of levels.
The maximum gap is 65 dbar for core pressures up to 1,000 dbar and 105 dbar for
deeper cores.

## Surface eddies and currents

**META.** Put the four [META3.2 DT allsat](https://doi.org/10.24400/527896/a01-2022.005.220209)
NetCDF files in `meta_root`. Use the short and long trajectories for each polarity
from 1 January 1993 to 9 February 2022. The `meta` step writes daily eddy centers
to `META_tracks_root/global_ocean/{acs,acl,cs,cl}_daily.parquet`. These tables contain
`time`, `track_id`, `center_lon`, `center_lat` and effective `radius` in meters.

Generated using AVISO+ Products. SSALTO/DUACS produced the atlas in collaboration
with IMEDEA. [AVISO+](https://www.aviso.altimetry.fr/) distributes it with support
from CNES.

**GLORYS.** The `eke` and `surface_uv` steps read daily
[GLORYS12V1](https://doi.org/10.48670/moi-00021) velocities for 2002–2022
(Copernicus Marine Service, version 202311). The expected path is
`glorys_root/YYYY/MM/mercatorglorys12v1_gl12_mean_YYYYMMDD_R*`.

If you have already processed these inputs, set `glorys_processed` to the directory
containing `eke.zarr` and `glorys_surface_uv_cache` to the directory containing
`coords.npz` and the monthly `surface_uv_YYYYMM.npz` files.

## World Ocean Atlas and grids

Use the monthly 1° objectively analyzed fields from
[World Ocean Atlas 2023](https://doi.org/10.25921/va26-hv25). Under `woa23_root`,
provide the following files for each month (`MM` = `01` through `12`).

| Variable | Path | Years |
|---|---|---|
| Temperature | `temperature/woa23_decav_tMM_01.nc` | 1955–2022 |
| Salinity | `salinity/woa23_decav_sMM_01.nc` | 1955–2022 |
| Oxygen | `oxygen/woa23_all_oMM_01.nc` | 1965–2022 |

Set `gpd_world_shp` to the Natural Earth 1:110m admin-0 countries shapefile
for the mean EKE quintiles. Cartopy downloads the 110m physical land layer
on first use. For offline plotting, install it in the Cartopy data directory.

Table S4b uses a common vertical grid from the OFES NP30 ocean simulation.
[common_vertical_grid.csv](common_vertical_grid.csv) supplies all 75 tracer depths
and cell boundaries needed for this comparison. The columns
`level_depth_m`, `cell_top_m` and `cell_bottom_m` are in meters.
