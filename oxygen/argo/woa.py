"""WOA23 fields, isopycnal interpolation and surface hydrographic backgrounds."""

from pathlib import Path

import gsw
from netCDF4 import Dataset
import numpy as np

from oxygen.core.config import _woa23_root
from oxygen.core.geo import _minimal_lon_diff_deg
from oxygen.core.region import _residual_basin_of


def _woa23_field(variable: str, month: int, root: str | Path | None = None) -> dict:
    period, letter = {'temperature': ('decav', 't'), 'salinity': ('decav', 's'), 'oxygen': ('all', 'o')}[variable]
    path = (Path(root) if root is not None else _woa23_root) / variable / f'woa23_{period}_{letter}{month:02d}_01.nc'
    if not path.exists():
        raise FileNotFoundError(f'WOA23 file not found: {path}')
    with Dataset(str(path), 'r') as nc:
        return {
            'lon': np.asarray(nc.variables['lon'][:], dtype=float),
            'lat': np.asarray(nc.variables['lat'][:], dtype=float),
            'depth': np.asarray(nc.variables['depth'][:], dtype=float),
            'data': np.ma.filled(nc.variables[f'{letter}_an'][0].astype(float), np.nan),
        }


_woa23_watermass_cache: dict = {}


def _woa23_watermass_fields(root: str | Path | None = None) -> dict:
    key = str(Path(root) if root is not None else _woa23_root)
    if key not in _woa23_watermass_cache:
        grid = _woa23_field('temperature', 1, root)
        mean = {variable: np.mean(np.stack([_woa23_field(variable, month, root)['data'] for month in range(1, 13)]),
                                  axis=0) for variable in ('temperature', 'salinity', 'oxygen')}
        lon, lat, depth = grid['lon'], grid['lat'], grid['depth']
        pressure = gsw.p_from_z(-depth[:, None, None], lat[None, :, None])
        absolute_salinity = gsw.SA_from_SP(mean['salinity'], pressure, lon[None, None, :], lat[None, :, None])
        theta = gsw.pt0_from_t(absolute_salinity, mean['temperature'], pressure)
        conservative = gsw.CT_from_pt(absolute_salinity, theta)
        sigma0 = gsw.sigma0(absolute_salinity, conservative)
        _woa23_watermass_cache[key] = {
            'lon': lon, 'lat': lat,
            'sigma0_envelope': np.maximum.accumulate(np.where(np.isfinite(sigma0), sigma0, np.inf), axis=0),
            'spice': gsw.spiciness0(absolute_salinity, conservative), 'o2': mean['oxygen'],
            'aou': gsw.O2sol_SP_pt(mean['salinity'], theta) - mean['oxygen'],
            'depth': np.broadcast_to(depth[:, None, None], sigma0.shape),
        }
    return _woa23_watermass_cache[key]


def _woa23_on_isopycnal(fields: dict, target: float) -> dict:
    """Interpolate the mean of the twelve monthly climatologies on the requested density surface."""
    envelope = fields['sigma0_envelope']
    reached = envelope >= target
    first = reached.argmax(axis=0)
    level = np.clip(first, 1, None)[None]
    upper = np.take_along_axis(envelope, level - 1, 0)[0]
    lower = np.take_along_axis(envelope, level, 0)[0]
    valid = reached.any(axis=0) & (first > 0) & np.isfinite(upper) & np.isfinite(lower)
    with np.errstate(invalid='ignore', divide='ignore'):
        weight = np.where(valid, (target - upper) / np.where(valid, lower - upper, 1.0), np.nan)
    result = {}
    for name in ('spice', 'o2', 'aou', 'depth'):
        shallow = np.take_along_axis(fields[name], level - 1, 0)[0]
        result[name] = shallow + weight * (np.take_along_axis(fields[name], level, 0)[0] - shallow)
    return result


def _woa23_surface_months(root: str | Path | None = None) -> dict:
    sigma0, spice = [], []
    for month in range(1, 13):
        temperature = _woa23_field('temperature', month, root)
        salinity = _woa23_field('salinity', month, root)['data'][0]
        lon2d, lat2d = np.meshgrid(temperature['lon'], temperature['lat'])
        absolute_salinity = gsw.SA_from_SP(salinity, 0.0, lon2d, lat2d)
        conservative = gsw.CT_from_t(absolute_salinity, temperature['data'][0], 0.0)
        sigma0.append(gsw.sigma0(absolute_salinity, conservative))
        spice.append(gsw.spiciness0(absolute_salinity, conservative))
    return {'lon': temperature['lon'], 'lat': temperature['lat'], 'sigma0': np.stack(sigma0), 'spice': np.stack(spice)}


def _woa23_basin_domains(lat: np.ndarray, lon: np.ndarray) -> dict[str, np.ndarray]:
    sectors = np.array([[_residual_basin_of(float(la), float(lo), so_lat=-90.0) for lo in lon] for la in lat])
    domains = {basin: sectors == basin for basin in ('Pacific', 'Atlantic', 'Indian')}

    domains['Atlantic'] |= sectors == 'Arctic'
    domains['SO'] = sectors != 'Arctic'
    return domains


def _woa23_value_at(field: np.ndarray, lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> float:
    iy = int(np.argmin(np.abs(lat - lat0)))
    ix = int(np.argmin(np.abs(_minimal_lon_diff_deg(lon, lon0))))
    if np.isfinite(field[iy, ix]):
        return float(field[iy, ix])
    block = field[max(iy - 1, 0):iy + 2][:, [(ix + offset) % lon.size for offset in (-1, 0, 1)]]
    return float(np.nanmean(block)) if np.isfinite(block).any() else np.nan


def _cos_weighted_abs_lat(mask: np.ndarray, lat2d: np.ndarray) -> float:
    if not mask.any():
        return np.nan
    weight = np.cos(np.deg2rad(lat2d[mask]))
    return float(np.sum(np.abs(lat2d[mask]) * weight) / weight.sum())


def _cos_weighted_mean_lon(mask: np.ndarray, lat2d: np.ndarray, lon2d: np.ndarray) -> float:
    """Use a circular mean weighted by the cosine of latitude."""
    if not mask.any():
        return np.nan
    weight = np.cos(np.deg2rad(lat2d[mask]))
    unit_vectors = np.exp(1j * np.deg2rad(lon2d[mask]))
    return float(np.rad2deg(np.angle(np.sum(weight * unit_vectors))))
