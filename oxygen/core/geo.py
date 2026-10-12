"""Longitude wrapping, spherical distance and land geometry."""

import numpy as np
import pandas as pd
import geopandas as gpd
from pathlib import Path

from oxygen.core.config import _PATHS_CFG


def _load_world_geodataframe():
    cfg_paths = _PATHS_CFG.get('paths', {}) if isinstance(_PATHS_CFG, dict) else {}
    shp_path = Path(cfg_paths.get('gpd_world_shp', './external/natural_earth/ne_110m_admin_0_countries.shp'))
    return gpd.read_file(str(shp_path))


def _minimal_lon_diff_deg(lon: float | np.ndarray, lon0: float) -> np.ndarray:
    """Return signed differences across the dateline."""

    d = np.asarray(lon) - lon0
    return (d + 180.0) % 360.0 - 180.0


def _normalize_lon_array(val: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(val, dtype=float)
    return (arr + 180.0) % 360.0 - 180.0


def great_circle_distance_m(lon: float | np.ndarray, lat: float | np.ndarray,
                            lon0: float, lat0: float, wrap_dateline: bool = True,
                            radius_earth_m: float = 6371000.0) -> np.ndarray:
    """Compute spherical distances in meters."""

    lon_arr = np.asarray(lon, dtype=float)
    lat_arr = np.asarray(lat, dtype=float)
    dlon_deg = _minimal_lon_diff_deg(lon_arr, lon0) if wrap_dateline else (lon_arr - lon0)
    dlat_deg = lat_arr - lat0
    dlon = np.deg2rad(dlon_deg)
    dlat = np.deg2rad(dlat_deg)
    lat1 = np.deg2rad(lat0)
    lat2 = np.deg2rad(lat_arr)
    sin_dlat = np.sin(dlat / 2.0)
    sin_dlon = np.sin(dlon / 2.0)
    a = sin_dlat**2 + np.cos(lat1) * np.cos(lat2) * sin_dlon**2

    c = 2.0 * np.arcsin(np.minimum(1.0, np.sqrt(a)))
    dist = radius_earth_m * c
    if np.ndim(dist) == 0:
        return float(dist)
    return dist


def _to_continuous_lon(lon_vals: np.ndarray, lon_ref: float, crosses_dateline: bool) -> np.ndarray:
    lon_norm = _normalize_lon_array(lon_vals)
    if not crosses_dateline:
        return lon_norm
    lon_cont = lon_norm.copy()
    lon_cont[lon_cont < lon_ref] += 360.0
    return lon_cont


def _spherical_unit_vectors(
    longitude: np.ndarray | pd.Series,
    latitude: np.ndarray | pd.Series,
) -> np.ndarray:
    lon_rad = np.deg2rad(np.asarray(longitude, dtype=float))
    lat_rad = np.deg2rad(np.asarray(latitude, dtype=float))
    cos_lat = np.cos(lat_rad)
    return np.column_stack(
        (
            cos_lat * np.cos(lon_rad),
            cos_lat * np.sin(lon_rad),
            np.sin(lat_rad),
        )
    )


def _vector_great_circle_distance_km(
    lon: float,
    lat: float,
    other_lon: np.ndarray,
    other_lat: np.ndarray,
) -> np.ndarray:
    # Control matching uses a mean Earth radius of 6371.0088 km.
    lon0 = np.deg2rad(float(lon))
    lat0 = np.deg2rad(float(lat))
    lon1 = np.deg2rad(np.asarray(other_lon, dtype=float))
    lat1 = np.deg2rad(np.asarray(other_lat, dtype=float))
    dlon = (lon1 - lon0 + np.pi) % (2.0 * np.pi) - np.pi
    dlat = lat1 - lat0
    hav = np.sin(dlat / 2.0) ** 2 + np.cos(lat0) * np.cos(lat1) * np.sin(dlon / 2.0) ** 2
    return 6371.0088 * 2.0 * np.arcsin(np.sqrt(np.clip(hav, 0.0, 1.0)))
