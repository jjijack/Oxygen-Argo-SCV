"""Count observations on the common geographical grid."""

import numpy as np
import pandas as pd
import geopandas as gpd
import math

from oxygen.core import region as _region
from oxygen.core.detection import _format_detection_value
from oxygen.core.geo import _load_world_geodataframe, _normalize_lon_array, _to_continuous_lon
from oxygen.core.region import _current_region_key, _filter_table_to_current_region, _shared_output_dir
from oxygen.core.stats import _binomial_wilson_interval


def _build_euler_grid_edges(grid_step_deg: float = 1.0) -> tuple[np.ndarray, np.ndarray, dict]:
    if grid_step_deg <= 0:
        raise ValueError("grid_step_deg must exceed 0")

    lon_min_cfg = float(_region.lonmin)
    lon_max_cfg = float(_region.lonmax)
    lat_min_cfg = float(_region.latmin)
    lat_max_cfg = float(_region.latmax)

    lon_min_norm = float(_normalize_lon_array(lon_min_cfg))
    lon_max_norm = float(_normalize_lon_array(lon_max_cfg))
    crosses_dateline = bool(_region._REGION_CFG.get('crosses_dateline') and (lon_max_norm < lon_min_norm))

    lon_start = lon_min_norm
    lon_end = lon_max_norm + (360.0 if crosses_dateline else 0.0)

    raw_span = abs(lon_max_cfg - lon_min_cfg)
    eff_span = (lon_max_norm - lon_min_norm) % 360.0
    is_global_lon = (raw_span >= 359.5) or (eff_span >= 359.5) or np.isclose(eff_span, 0.0, atol=1e-6)
    if is_global_lon:
        lon_start = -180.0
        lon_end = 180.0
        crosses_dateline = False

    lon_floor = math.floor(lon_start / grid_step_deg) * grid_step_deg
    lon_ceil = math.ceil(lon_end / grid_step_deg) * grid_step_deg
    lat_floor = math.floor(lat_min_cfg / grid_step_deg) * grid_step_deg
    lat_ceil = math.ceil(lat_max_cfg / grid_step_deg) * grid_step_deg

    lon_edges = np.arange(lon_floor, lon_ceil + grid_step_deg * 0.5, grid_step_deg, dtype=float)
    lat_edges = np.arange(lat_floor, lat_ceil + grid_step_deg * 0.5, grid_step_deg, dtype=float)

    if lon_edges.size < 2:
        lon_edges = np.array([lon_floor, lon_floor + grid_step_deg], dtype=float)
    if lat_edges.size < 2:
        lat_edges = np.array([lat_floor, lat_floor + grid_step_deg], dtype=float)

    meta = {
        'grid_step_deg': float(grid_step_deg),
        'crosses_dateline': bool(crosses_dateline),
        'lon_start_continuous': float(lon_floor),
        'lon_end_continuous': float(lon_ceil),
        'region_key': _current_region_key(),
    }
    return lon_edges, lat_edges, meta


def _build_ocean_mask_for_grid(grid):
    """Return a mask that is true where grid centers fall outside land polygons."""
    lon, lat = grid['lon_edges'], grid['lat_edges']
    x, y = np.meshgrid((lon[:-1] + lon[1:]) / 2, (lat[:-1] + lat[1:]) / 2)
    world = _load_world_geodataframe()[['geometry']].to_crs('EPSG:4326')
    if not world.geometry.notna().any() or world.geometry.is_empty.all():
        raise ValueError('Natural Earth contains no land geometries.')
    points = gpd.GeoDataFrame(geometry=gpd.points_from_xy(_normalize_lon_array(x.ravel()), y.ravel()),
                              crs='EPSG:4326')
    land = gpd.sjoin(points, world, how='inner', predicate='within')
    ocean = np.ones(x.size, dtype=bool)
    ocean[land.index] = False
    return ocean.reshape(x.shape)


def _profile_counts(profiles, grid):
    """Count distinct casts per cell, with longitude continuous across the dateline."""
    casts = _filter_table_to_current_region(profiles, lon_col='lon', lat_col='lat')
    lon = _to_continuous_lon(casts.lon.to_numpy(float), grid['lon_start_continuous'],
                             grid['crosses_dateline'])
    x = np.digitize(lon, grid['lon_edges']) - 1
    y = np.digitize(casts.lat.to_numpy(float), grid['lat_edges']) - 1
    ny, nx = len(grid['lat_edges']) - 1, len(grid['lon_edges']) - 1
    inside = (x >= 0) & (x < nx) & (y >= 0) & (y < ny)
    cells = pd.DataFrame({'x': x, 'y': y, 'cast': casts.Profile_number.to_numpy()})
    cells = cells.loc[inside].drop_duplicates()
    counts = np.zeros((ny, nx), dtype=int)
    np.add.at(counts, (cells.y, cells.x), 1)
    return counts


def _eke_quintile_edges(eke_euler, start_year, end_year):
    """Use all sampled ocean cells, including casts without usable oxygen, to set the bins."""
    path = _shared_output_dir('statistics', _current_region_key()) / 'all_region_argo_2002_2023.parquet'
    casts = pd.read_parquet(path, columns=['Profile_number', 'Year', 'Longitude', 'Latitude'])
    casts = casts.loc[casts.Year.between(start_year, end_year)].rename(
        columns={'Longitude': 'lon', 'Latitude': 'lat'})
    grid, eke = eke_euler['grid'], eke_euler['eke_grid']
    sampled = _profile_counts(casts, grid) > 0
    mask = sampled & _build_ocean_mask_for_grid(grid) & np.isfinite(eke) & (eke >= 0)
    return np.unique(np.quantile(eke[mask], np.linspace(0, 1, 6)))


def build_do_threshold_eke_binned_summary(profiles, eke_euler, thresholds, bin_edges):
    """Pool eligible casts using the same EKE boundaries for all peak thresholds."""
    grid, eke = eke_euler['grid'], eke_euler['eke_grid']
    total = _profile_counts(profiles, grid)
    sampled = (total > 0) & np.isfinite(eke) & (eke >= 0)
    rows = []
    for threshold in thresholds:
        tag = _format_detection_value(threshold)
        positive = _profile_counts(profiles.loc[profiles[f'has_delta_do_{tag}']], grid)
        for index, (lower, upper) in enumerate(zip(bin_edges[:-1], bin_edges[1:]), start=1):
            last = index == len(bin_edges) - 1
            mask = sampled & (eke >= lower) & ((eke <= upper) if last else (eke < upper))
            numerator, denominator = int(positive[mask].sum()), int(total[mask].sum())
            low, high = _binomial_wilson_interval(numerator, denominator)
            rows.append({
                'threshold_label': f'DO{tag}', 'threshold_umol_kg': float(threshold),
                'eke_bin': index, 'eke_bin_label': f'Q{index}',
                'eke_lower': lower, 'eke_upper': upper,
                'eke_median': float(np.median(eke[mask])) if mask.any() else np.nan,
                'n_grid_cells': int(mask.sum()), 'anomaly_numerator': numerator,
                'sampled_profile_denominator': denominator,
                'occurrence_rate': numerator / denominator if denominator else np.nan,
                'confidence_interval_low': low, 'confidence_interval_high': high,
                'min_profiles_per_cell': 1,
            })
    return pd.DataFrame(rows)
