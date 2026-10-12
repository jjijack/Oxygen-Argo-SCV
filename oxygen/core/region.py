"""Regional bounds, basin assignments and shared output directories."""

from pathlib import Path

import numpy as np
import pandas as pd

from oxygen.core.config import _load_region_config, plots_output_root
from oxygen.core.geo import _normalize_lon_array


_REGION_CFG = _load_region_config()

lonmin, lonmax = _REGION_CFG['lon_min'], _REGION_CFG['lon_max']

latmin, latmax = _REGION_CFG['lat_min'], _REGION_CFG['lat_max']


def _shared_output_dir(
    fn_name: str,
    region_slug: str | None = None,
    plots_root: str | Path | None = None,
) -> Path:
    slug = region_slug or _current_region_key()
    base = Path(plots_root) if plots_root is not None else Path(plots_output_root)
    return base / 'shared' / str(slug) / fn_name


def _region_lon_mask(lon_vals: np.ndarray, lon_min_cfg: float, lon_max_cfg: float) -> np.ndarray:
    lon_arr = np.asarray(lon_vals, dtype=float)
    if lon_arr.size == 0:
        return np.zeros(0, dtype=bool)

    lon_min_norm = float(_normalize_lon_array(lon_min_cfg))
    lon_max_norm = float(_normalize_lon_array(lon_max_cfg))

    raw_span = abs(float(lon_max_cfg) - float(lon_min_cfg))
    eff_span = (lon_max_norm - lon_min_norm) % 360.0
    is_global_lon = (
        (raw_span >= 359.5)
        or (eff_span >= 359.5)
        or np.isclose(eff_span, 0.0, atol=1e-6)
    )
    if is_global_lon:
        return np.ones(lon_arr.shape, dtype=bool)

    lon_norm = _normalize_lon_array(lon_arr)
    if lon_min_norm <= lon_max_norm:
        return (lon_norm >= lon_min_norm) & (lon_norm <= lon_max_norm)
    return (lon_norm >= lon_min_norm) | (lon_norm <= lon_max_norm)


def switch_region(
    region_name: str,
    config_path: str | Path = 'config/regions.yml',
    verbose: bool = True,
):
    """Select the configured analysis bounds for subsequent producers."""

    global _REGION_CFG, lonmin, lonmax, latmin, latmax
    new_cfg = _load_region_config(config_path=config_path, region=region_name)
    _REGION_CFG = new_cfg
    lonmin, lonmax = _REGION_CFG['lon_min'], _REGION_CFG['lon_max']
    latmin, latmax = _REGION_CFG['lat_min'], _REGION_CFG['lat_max']
    if verbose:
        print(f"[RegionConfig] {region_name}: lon[{lonmin}, {lonmax}], lat[{latmin}, {latmax}]")


def _current_region_key() -> str:
    return _REGION_CFG['name'].lower().replace(' ', '_')


def _residual_basin_of(lat: float, lon: float, so_lat: float = -40.0) -> str:
    """Assign each cast to a single basin for control matching."""

    if lat < so_lat:
        return 'SO'
    if lat > 66:
        return 'Arctic'
    lon360 = lon % 360
    if 105 <= lon360 < 120 and -8 <= lat <= 30:
        return 'Pacific'
    if (
        (20 <= lon360 < 120 and lat <= 30)
        or (120 <= lon360 < 142 and lat < -10)
        or (142 <= lon360 < 147 and lat < -30)
    ):
        return 'Indian'
    divide = 290.0 if lat < 9 else 276.0 if lat < 15 else 269.0 if lat < 17 else 262.0
    return 'Pacific' if 100 <= lon360 < divide else 'Atlantic'


def _filter_table_to_current_region(
    df: pd.DataFrame,
    *,
    lon_col: str = 'Longitude',
    lat_col: str = 'Latitude',
) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    if lon_col not in df.columns or lat_col not in df.columns:
        return df.copy()

    lon_vals = pd.to_numeric(df[lon_col], errors='coerce').to_numpy(dtype=float, copy=False)
    lat_vals = pd.to_numeric(df[lat_col], errors='coerce').to_numpy(dtype=float, copy=False)
    lon_mask = _region_lon_mask(lon_vals, lonmin, lonmax)
    lat_mask = (lat_vals >= latmin) & (lat_vals <= latmax)
    return df[lon_mask & lat_mask].copy()
