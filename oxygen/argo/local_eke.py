"""GLORYS surface-velocity caches and profile-local EKE comparisons."""

from concurrent.futures import ProcessPoolExecutor, as_completed as futures_as_completed
import json
import os
from pathlib import Path
import time as tm

from netCDF4 import Dataset
import numpy as np
import pandas as pd

from oxygen.argo.glorys import get_glorys_filepath
from oxygen.core.config import _PROC_CFG, _glorys_surface_uv_cache_root
from oxygen.core.detection import _format_detection_value, DetectionConfig
from oxygen.core.region import _current_region_key
from oxygen.core.stats import _mantel_haenszel_from_strata


_LOCAL_EKE_SCALES = ('box', 'point')


_LOCAL_EKE_REGION_GROUPS = ('Pacific excluding KE', 'Southern Ocean', 'Atlantic', 'Indian')


_LOCAL_EKE_VARIANTS = (
    ('main', 'box', 'same_window', False),
    ('point', 'point', 'same_window', False),
    ('all_days', 'box', 'all_days', False),
    ('point_all_days', 'point', 'all_days', False),
    ('argo_sampled', 'box', 'argo_sampled', False),
    ('point_argo_sampled', 'point', 'argo_sampled', False),
    ('resolution_strata', 'box', 'same_window', True),
)


_LOCAL_EKE_WORKER: dict = {}


def _argo_local_eke_config() -> dict:
    return _PROC_CFG['processing']['argo_local_eke']


def _glorys_surface_uv_month(year: int, month: int, cache_dir: Path, scale: float, fill: int) -> dict:
    dest = cache_dir / f'surface_uv_{year}{month:02d}.npz'
    if dest.exists():
        return {'month': f'{year}{month:02d}', 'state': 'cached'}
    start = tm.monotonic()
    days = pd.date_range(f'{year}-{month:02d}-01', periods=pd.Period(f'{year}-{month:02d}').days_in_month, freq='D')
    packed = {}
    for index, day in enumerate(days):
        with Dataset(get_glorys_filepath(day)) as ds:
            for name in ('uo', 'vo'):
                var = ds[name]
                if (abs(float(var.scale_factor) - scale) > 1e-12 or float(var.add_offset) != 0.0
                        or int(var._FillValue) != fill):
                    raise ValueError(f'GLORYS {day:%Y-%m-%d} {name}: packing differs from the cache.')
                var.set_auto_maskandscale(False)
                field = var[0, 0, :, :]
                if name not in packed:
                    packed[name] = np.empty((len(days),) + field.shape, np.int16)
                packed[name][index] = field
    tmp = dest.with_name(f'{dest.stem}.{os.getpid()}.tmp.npz')
    np.savez_compressed(tmp, u=packed['uo'], v=packed['vo'], dates=days.values.astype('datetime64[D]'))
    tmp.replace(dest)
    return {'month': f'{year}{month:02d}', 'state': 'written', 'seconds': round(tm.monotonic() - start, 1)}


def build_glorys_surface_uv_cache(
    start_year: int | None = None,
    end_year: int | None = None,
    workers: int = 2,
    cache_dir: str | Path | None = None,
) -> dict:
    """Store daily surface velocities in monthly blocks for repeated sampling."""

    cfg = _argo_local_eke_config()
    first = int(start_year) if start_year is not None else int(cfg['reference_years'][0])
    last = int(end_year) if end_year is not None else int(cfg['reference_years'][1])
    cache = Path(cache_dir) if cache_dir is not None else _glorys_surface_uv_cache_root
    cache.mkdir(parents=True, exist_ok=True)
    with Dataset(get_glorys_filepath(pd.Timestamp(first, 1, 1))) as ds:
        scale, fill = float(ds['uo'].scale_factor), int(ds['uo']._FillValue)
        np.savez(cache / 'coords.npz', lon=ds['longitude'][:].data, lat=ds['latitude'][:].data,
                 scale_factor=scale, fill_value=fill)
    jobs = [(year, month) for year in range(first, last + 1) for month in range(1, 13)]
    months = []
    with ProcessPoolExecutor(max_workers=int(workers)) as executor:
        futures = [executor.submit(_glorys_surface_uv_month, year, month, cache, scale, fill)
                   for year, month in jobs]
        for future in futures_as_completed(futures):
            months.append(future.result())
            print(f'[GLORYS] {len(months)}/{len(jobs)} {months[-1]}', flush=True)
    return {'cache_dir': cache, 'months': sorted(months, key=lambda m: m['month'])}


def _glorys_surface_uv_coords(cache_dir: Path) -> dict:
    with np.load(cache_dir / 'coords.npz') as coords:
        return {
            'lon': coords['lon'].astype(np.float64), 'lat': coords['lat'].astype(np.float64),
            'scale_factor': float(coords['scale_factor']), 'fill_value': int(coords['fill_value']),
        }


def _surface_uv_reference_chunk(paths: list[Path], fill: int) -> dict:
    sums = None
    for path in paths:
        with np.load(path) as month:
            u, v = month['u'], month['v']
        valid = (u != fill) & (v != fill)
        if sums is None:
            shape = u.shape[1:]
            sums = {'u': np.zeros(shape, np.int64), 'v': np.zeros(shape, np.int64), 'n': np.zeros(shape, np.int32)}
        sums['u'] += np.where(valid, u, 0).sum(axis=0, dtype=np.int64)
        sums['v'] += np.where(valid, v, 0).sum(axis=0, dtype=np.int64)
        sums['n'] += valid.sum(axis=0, dtype=np.int32)
    return sums


def _glorys_surface_uv_reference(cache_dir: Path, years: tuple[int, int], workers: int) -> Path:
    """Accumulate the long-term mean velocity at each wet grid point."""
    path = cache_dir / f'reference_{years[0]}_{years[1]}.npz'
    if path.exists():
        return path
    coords = _glorys_surface_uv_coords(cache_dir)
    files = [cache_dir / f'surface_uv_{year}{month:02d}.npz'
             for year in range(years[0], years[1] + 1) for month in range(1, 13)]
    missing = [file.name for file in files if not file.exists()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} monthly caches are missing (first: {missing[0]}); '
                                'run build_glorys_surface_uv_cache first.')
    total = None
    with ProcessPoolExecutor(max_workers=int(workers)) as executor:
        chunks = [files[index::workers] for index in range(workers)]
        for part in executor.map(_surface_uv_reference_chunk, chunks, [coords['fill_value']] * len(chunks)):
            if total is None:
                total = part
            else:
                for key in total:
                    total[key] += part[key]
    count = total['n']
    with np.errstate(invalid='ignore', divide='ignore'):
        mean_u = np.where(count > 0, total['u'] * coords['scale_factor'] / count, np.nan)
        mean_v = np.where(count > 0, total['v'] * coords['scale_factor'] / count, np.nan)
    np.savez(path, mean_u=mean_u, mean_v=mean_v, count=count)
    print(f'[*] Mean surface velocity {years[0]}–{years[1]} saved to {path}')
    return path


class _LocalEkeSampler:
    def __init__(self, lon: np.ndarray, lat: np.ndarray, plon: np.ndarray, plat: np.ndarray, box_half: float):
        self.nlat, self.nlon = len(lat), len(lon)

        lon_wrap = np.append(lon, lon[0] + 360.0)
        ix = np.clip(np.searchsorted(lon_wrap, plon, side='right') - 1, 0, self.nlon - 1)
        fx = (plon - lon_wrap[ix]) / (lon_wrap[ix + 1] - lon_wrap[ix])
        iy = np.clip(np.searchsorted(lat, plat, side='right') - 1, 0, self.nlat - 2)
        fy = (plat - lat[iy]) / (lat[iy + 1] - lat[iy])
        self.corners = [(iy, ix, (1 - fx) * (1 - fy)), (iy, (ix + 1) % self.nlon, fx * (1 - fy)),
                        (iy + 1, ix, (1 - fx) * fy), (iy + 1, (ix + 1) % self.nlon, fx * fy)]
        self.point_ok = (plat >= lat[0]) & (plat <= lat[-1])

        self.pad = int(np.ceil(box_half / np.nanmin(np.diff(lon)))) + 2
        lon_ext = np.concatenate([lon[-self.pad:] - 360.0, lon, lon[:self.pad] + 360.0])
        self.x0 = np.searchsorted(lon_ext, plon - box_half, side='left')
        self.x1 = np.searchsorted(lon_ext, plon + box_half, side='right')
        self.y0 = np.searchsorted(lat, plat - box_half, side='left')
        self.y1 = np.searchsorted(lat, plat + box_half, side='right')
        self.box_ok = (plat - box_half >= lat[0]) & (plat + box_half <= lat[-1])
        self.weight = np.cos(np.deg2rad(lat))[:, None]

    def point(self, energy: np.ndarray) -> np.ndarray:
        out = np.zeros(len(self.point_ok))
        ok = self.point_ok.copy()
        for iy, ix, weight in self.corners:
            value = energy[iy, ix]
            ok &= np.isfinite(value) | (weight == 0)
            out += np.where(weight > 0, value * weight, 0.0)
        out[~ok] = np.nan
        return out

    def box(self, energy: np.ndarray) -> np.ndarray:
        ext = np.concatenate([energy[:, -self.pad:], energy, energy[:, :self.pad]], axis=1)
        valid = np.isfinite(ext)
        weighted_sum = np.zeros((self.nlat + 1, ext.shape[1] + 1))
        weighted_count = np.zeros_like(weighted_sum)
        weighted_sum[1:, 1:] = np.cumsum(np.cumsum(np.where(valid, ext, 0.0) * self.weight, axis=0), axis=1)
        weighted_count[1:, 1:] = np.cumsum(np.cumsum(valid * self.weight, axis=0), axis=1)

        def window(table):
            return table[self.y1, self.x1] - table[self.y0, self.x1] - table[self.y1, self.x0] + table[self.y0, self.x0]

        numerator, denominator = window(weighted_sum), window(weighted_count)
        out = np.divide(numerator, denominator, out=np.full(len(numerator), np.nan), where=denominator > 1e-10)
        out[~self.box_ok] = np.nan
        return out


def _local_eke_worker_init(lon, lat, plon, plat, box_half, reference_path, series_paths, scale, fill, t0, ndays):
    with np.load(reference_path) as reference:
        _LOCAL_EKE_WORKER['mean_u'], _LOCAL_EKE_WORKER['mean_v'] = reference['mean_u'], reference['mean_v']
    _LOCAL_EKE_WORKER['sampler'] = _LocalEkeSampler(lon, lat, plon, plat, box_half)
    _LOCAL_EKE_WORKER['series'] = {key: np.load(path, mmap_mode='r+') for key, path in series_paths.items()}
    _LOCAL_EKE_WORKER.update(scale=scale, fill=fill, t0=t0, ndays=ndays)


def _local_eke_sample_month(path: Path) -> str:
    with np.load(path) as month:
        u, v, dates = month['u'], month['v'], month['dates']
    worker = _LOCAL_EKE_WORKER
    rows = (dates.astype('datetime64[D]') - worker['t0']).astype(int)
    for index, row in enumerate(rows):
        if row < 0 or row >= worker['ndays']:
            continue
        uf = np.where(u[index] == worker['fill'], np.nan, u[index] * worker['scale']) - worker['mean_u']
        vf = np.where(v[index] == worker['fill'], np.nan, v[index] * worker['scale']) - worker['mean_v']
        energy = 0.5 * (uf * uf + vf * vf)
        worker['series']['point'][row] = worker['sampler'].point(energy).astype(np.float32)
        worker['series']['box'][row] = worker['sampler'].box(energy).astype(np.float32)
    for array in worker['series'].values():
        array.flush()
    return path.name


def _same_calendar_day_index(dates: pd.DatetimeIndex, year: int, t0: np.datetime64) -> np.ndarray:
    month_start = (np.full(len(dates), year - 1970) * 12 + (dates.month.to_numpy() - 1)).astype('datetime64[M]')
    days_in_month = ((month_start + 1).astype('datetime64[D]') - month_start.astype('datetime64[D]')).astype(int)
    day = np.minimum(dates.day.to_numpy(), days_in_month)
    return ((month_start.astype('datetime64[D]') + (day - 1)) - t0).astype(int)


def _local_eke_windows(block: np.ndarray, dates: pd.DatetimeIndex, years: np.ndarray, t0: np.datetime64,
                       half: int) -> dict:
    """Compare the observation window with full windows in other years and the daily mean."""
    ndays, count = block.shape
    finite = np.isfinite(block)
    cumsum = np.vstack([np.zeros((1, count)), np.cumsum(np.where(finite, block, 0.0), axis=0)])
    cumcount = np.vstack([np.zeros((1, count), np.int64), np.cumsum(finite, axis=0)])
    columns = np.arange(count)

    def window(position):
        low, high = np.clip(position - half, 0, ndays), np.clip(position + half + 1, 0, ndays)
        n = cumcount[high, columns] - cumcount[low, columns]
        mean = np.divide(cumsum[high, columns] - cumsum[low, columns], n, out=np.full(count, np.nan), where=n > 0)
        full = (position >= half) & (position + half < ndays) & (n == 2 * half + 1)
        return mean, full

    observed, observed_full = window((dates.values.astype('datetime64[D]') - t0).astype(int))
    event_year = dates.year.to_numpy()
    history = np.full((len(years), count), np.nan)
    for index, year in enumerate(years):
        mean, full = window(_same_calendar_day_index(dates, int(year), t0))
        history[index] = np.where(full & (event_year != year), mean, np.nan)
    norm_windows = np.isfinite(history).sum(axis=0)
    all_days = finite.sum(axis=0)
    return {
        'E_obs': np.where(observed_full, observed, np.nan), 'full_window': observed_full,
        'E_norm': np.divide(np.nansum(history, axis=0), norm_windows, out=np.full(count, np.nan),
                            where=norm_windows > 0),
        'norm_windows': norm_windows,
        'E_all': np.divide(np.where(finite, block, 0.0).sum(axis=0), all_days, out=np.full(count, np.nan),
                           where=all_days > 0),
        'all_days': all_days,
    }


def _argo_local_eke_profiles(start: np.datetime64, end: np.datetime64) -> pd.DataFrame:
    occurrence = pd.read_parquet(
        DetectionConfig().output_dir('argo_do_occurrence', _current_region_key())
        / 'argo_do_occurrence_profiles.parquet'
    )
    day = occurrence['date'].values.astype('datetime64[D]')
    profiles = occurrence[(day >= start) & (day <= end)].sort_values('Profile_number').reset_index(drop=True)
    profiles['lon_wrapped'] = ((profiles['lon'].astype(np.float64) + 180.0) % 360.0) - 180.0
    return profiles


def build_argo_local_eke_table(
    workers: int = 6,
    cache_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    save_data: bool = True,
) -> pd.DataFrame:
    """Sample EKE at the cast and over its surrounding box for the same observation dates."""

    cfg = _argo_local_eke_config()
    years = (int(cfg['reference_years'][0]), int(cfg['reference_years'][1]))
    half, box_half = int(cfg['window_half_days']), float(cfg['box_half_width_deg'])
    cache = Path(cache_dir) if cache_dir is not None else _glorys_surface_uv_cache_root
    t0 = np.datetime64(f'{years[0]}-01-01', 'D')
    t1 = np.datetime64(f'{years[1]}-12-31', 'D')
    ndays = int((t1 - t0).astype(int)) + 1
    profiles = _argo_local_eke_profiles(t0, t1)

    # A daily series covers every date at its fixed sampling position.
    energy_dir = cache / 'argo_profile_energy'
    series_paths = {scale: energy_dir / f'daily_eke_{scale}.npy' for scale in _LOCAL_EKE_SCALES}
    settings = {'reference_years': list(years), 'box_half_width_deg': box_half, 'profiles': int(len(profiles)),
                'days': ndays}
    marker = energy_dir / 'complete.json'
    saved_list = energy_dir / 'profiles.parquet'
    reuse = (marker.exists() and saved_list.exists() and json.loads(marker.read_text()) == settings
             and all(p.is_file() for p in series_paths.values())
             and np.array_equal(pd.read_parquet(saved_list)[['Profile_number', 'lon', 'lat']].to_numpy(float),
                                profiles[['Profile_number', 'lon', 'lat']].to_numpy(float)))
    if not reuse:
        reference_path = _glorys_surface_uv_reference(cache, years, int(workers))
        energy_dir.mkdir(parents=True, exist_ok=True)
        marker.unlink(missing_ok=True)
        for path in series_paths.values():
            array = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=(ndays, len(profiles)))
            array[:] = np.nan
            array.flush()
            del array
        profiles[['Profile_number', 'date', 'lon', 'lat']].to_parquet(saved_list, index=False)
        coords = _glorys_surface_uv_coords(cache)
        files = [cache / f'surface_uv_{year}{month:02d}.npz'
                 for year in range(years[0], years[1] + 1) for month in range(1, 13)]
        init = (coords['lon'], coords['lat'], profiles['lon_wrapped'].to_numpy(),
                profiles['lat'].astype(np.float64).to_numpy(), box_half, reference_path, series_paths,
                coords['scale_factor'], coords['fill_value'], t0, ndays)
        with ProcessPoolExecutor(max_workers=int(workers), initializer=_local_eke_worker_init, initargs=init) as executor:
            for index, _ in enumerate(executor.map(_local_eke_sample_month, files), 1):
                if index % 21 == 0:
                    print(f'[local eke] sampled {index}/{len(files)} months', flush=True)
        marker.write_text(json.dumps(settings))

    dates = pd.DatetimeIndex(profiles['date'])
    history_years = np.arange(years[0], years[1] + 1)
    table = profiles[['Profile_number']].copy()
    block_size = 4096
    for scale, path in series_paths.items():
        series = np.load(path, mmap_mode='r')
        parts = [pd.DataFrame(_local_eke_windows(np.asarray(series[:, start:start + block_size], dtype=np.float64),
                                                 dates[start:start + block_size], history_years, t0, half))
                 for start in range(0, len(profiles), block_size)]
        values = pd.concat(parts, ignore_index=True)
        for column in values.columns:
            table[f'{column}_{scale}'] = values[column].to_numpy()
        table[f'r_same_window_{scale}'] = table[f'E_obs_{scale}'] / table[f'E_norm_{scale}']
        table[f'r_all_days_{scale}'] = table[f'E_obs_{scale}'] / table[f'E_all_{scale}']
    if save_data:
        out_dir = (Path(output_dir) if output_dir is not None
                   else DetectionConfig().output_dir('argo_local_eke', _current_region_key()))
        out_dir.mkdir(parents=True, exist_ok=True)
        table.to_parquet(out_dir / 'argo_local_eke_profiles.parquet', index=False)
        print(f'[*] Argo local EKE table saved to {out_dir}')
    return table


def _cell_season_strata(frame: pd.DataFrame, cell_deg: float) -> np.ndarray:
    """Assign one geographic cell and meteorological season to each profile."""
    nx, ny = int(round(360.0 / cell_deg)), int(round(180.0 / cell_deg))
    cx = np.floor((frame['lon_wrapped'].to_numpy() + 180.0) / cell_deg).astype(int).clip(0, nx - 1)
    cy = np.floor((frame['lat'].astype(np.float64).to_numpy() + 90.0) / cell_deg).astype(int).clip(0, ny - 1)
    season = (pd.DatetimeIndex(frame['date']).month.to_numpy() % 12) // 3
    return (season * ny + cy) * nx + cx


def _local_eke_effects(weight: np.ndarray, elevated: np.ndarray, positive: np.ndarray, strata: np.ndarray,
                       n_strata: int) -> tuple[float, float, float, float]:
    a = np.bincount(strata, weight * (elevated & positive), n_strata)
    b = np.bincount(strata, weight * (elevated & ~positive), n_strata)
    c = np.bincount(strata, weight * (~elevated & positive), n_strata)
    d = np.bincount(strata, weight * (~elevated & ~positive), n_strata)
    odds_ratio = _mantel_haenszel_from_strata(a, b, c, d)
    with np.errstate(invalid='ignore', divide='ignore'):
        pos, neg = a + c, b + d
        both = (pos > 0) & (neg > 0)
        share_positive = a[both].sum() / pos[both].sum() if both.any() else np.nan
        share_negative = (pos[both] * b[both] / neg[both]).sum() / pos[both].sum() if both.any() else np.nan
        share_crude = b.sum() / neg.sum() if neg.sum() > 0 else np.nan
    return odds_ratio, share_positive, share_negative, share_crude


def _local_eke_relative_increase(share_positive, share_negative) -> np.ndarray:
    share_positive, share_negative = np.asarray(share_positive, float), np.asarray(share_negative, float)
    with np.errstate(invalid='ignore', divide='ignore'):
        relative = 100 * (share_positive / share_negative - 1)
    return np.where(share_negative == 0, np.where(share_positive > 0, np.inf, np.nan), relative)


def _local_eke_relative_interval(draws: np.ndarray) -> tuple[float, float, int, int, int]:
    finite, infinite = np.isfinite(draws), np.isposinf(draws)
    kept = draws[finite | infinite]
    counts = (int(finite.sum()), int(infinite.sum()), int(draws.size - kept.size))
    if not kept.size:
        return np.nan, np.nan, *counts
    methods = ('lower', 'higher') if infinite.any() else ('linear', 'linear')
    low, high = (float(np.percentile(kept, q, method=m)) for q, m in zip((2.5, 97.5), methods))
    return low, high, *counts


def _local_eke_elevated(frame: pd.DataFrame, scale: str, baseline: str, cell_deg: float) -> tuple[pd.DataFrame, np.ndarray]:
    full = frame[f'full_window_{scale}'].astype(bool)
    if baseline == 'same_window':
        keep = frame[f'r_same_window_{scale}'].notna() & full & (frame[f'norm_windows_{scale}'] > 0)
        kept = frame[keep].reset_index(drop=True)
        return kept, (kept[f'r_same_window_{scale}'] > 1).to_numpy()
    if baseline == 'all_days':
        kept = frame[frame[f'r_all_days_{scale}'].notna() & full].reset_index(drop=True)
        return kept, (kept[f'r_all_days_{scale}'] > 1).to_numpy()
    if baseline == 'argo_sampled':
        kept = frame[frame[f'E_obs_{scale}'].notna() & full].reset_index(drop=True)
        observed = kept[f'E_obs_{scale}'].to_numpy()
        median = pd.Series(observed).groupby(_cell_season_strata(kept, cell_deg)).transform('median').to_numpy()
        return kept, observed > median
    raise ValueError(f'Unknown local EKE baseline: {baseline}')


def summarize_argo_local_eke_association(
    thresholds: tuple[float, ...] = (20.0, 35.0, 50.0),
    output_dir: str | Path | None = None,
    save_data: bool = True,
) -> pd.DataFrame:
    """Compare positive and negative profiles within shared cell and season strata."""

    cfg = _argo_local_eke_config()
    cell_deg, split = float(cfg['stratum_cell_deg']), float(cfg['latitude_split_deg'])
    region_slug = _current_region_key()
    out_dir = (Path(output_dir) if output_dir is not None
               else DetectionConfig().output_dir('argo_local_eke', region_slug))
    local = pd.read_parquet(DetectionConfig().output_dir('argo_local_eke', region_slug)
                            / 'argo_local_eke_profiles.parquet')
    years = (int(cfg['reference_years'][0]), int(cfg['reference_years'][1]))
    profiles = _argo_local_eke_profiles(np.datetime64(f'{years[0]}-01-01', 'D'), np.datetime64(f'{years[1]}-12-31', 'D'))
    frame = profiles.merge(local, on='Profile_number', how='inner', validate='one_to_one')
    if len(frame) != len(local):
        raise ValueError('The local EKE table and the occurrence table hold different profiles; rebuild the local EKE table.')

    rows = []
    for variant, scale, baseline, resolution in _LOCAL_EKE_VARIANTS:
        kept, elevated = _local_eke_elevated(frame, scale, baseline, cell_deg)
        strata = _cell_season_strata(kept, cell_deg)
        if resolution:
            levels = kept['n_search_layer_levels'].to_numpy()
            strata = strata * 10 + np.digitize(levels, np.quantile(levels, [1 / 3, 2 / 3]))
        is_ke = kept['is_ke'].astype(bool).to_numpy()
        groups = {'Global': np.ones(len(kept), bool), 'KE': is_ke, 'Outside KE': ~is_ke}
        groups.update({region: kept['region'].eq(region).to_numpy() for region in _LOCAL_EKE_REGION_GROUPS})
        low = kept['lat'].abs().to_numpy() < split
        groups.update({f'Outside KE, equatorward of {split:g}°': ~is_ke & low,
                       f'Outside KE, poleward of {split:g}°': ~is_ke & ~low})
        platform = pd.factorize(kept['platform_number'])[0]
        n_platforms = platform.max() + 1
        cases = []
        for group, mask in groups.items():
            group_strata, _ = pd.factorize(strata[mask])
            n_strata = int(group_strata.max()) + 1 if len(group_strata) else 0
            for threshold in thresholds:
                positive = kept[f'has_delta_do_{_format_detection_value(float(threshold))}'].astype(bool).to_numpy()[mask]
                cases.append((group, float(threshold), mask, group_strata, n_strata, elevated[mask], positive))
        rng = np.random.default_rng(int(cfg['random_seed']))
        draws = int(cfg['bootstrap_iterations'])
        boot = np.empty((len(cases), draws, 4))
        for draw in range(draws):
            weight = np.bincount(rng.integers(0, n_platforms, n_platforms), minlength=n_platforms)[platform].astype(np.float64)
            for index, (_, _, mask, group_strata, n_strata, high, positive) in enumerate(cases):
                boot[index, draw] = _local_eke_effects(weight[mask], high, positive, group_strata, n_strata)
        for index, (group, threshold, mask, group_strata, n_strata, high, positive) in enumerate(cases):
            odds_ratio, share_positive, share_negative, share_crude = _local_eke_effects(
                np.ones(int(mask.sum())), high, positive, group_strata, n_strata)
            pos_strata = np.bincount(group_strata, positive.astype(float), n_strata)
            neg_strata = np.bincount(group_strata, (~positive).astype(float), n_strata)
            both = (pos_strata > 0) & (neg_strata > 0)
            matched_positive = positive & both[group_strata]
            positive_floats = int(pd.Series(platform[mask][matched_positive]).nunique())
            difference = boot[index, :, 1] - boot[index, :, 2]
            relative_low, relative_high, finite, infinite, undefined = _local_eke_relative_interval(
                _local_eke_relative_increase(boot[index, :, 1], boot[index, :, 2]))

            estimable = positive_floats >= 2
            rows.append({
                'variant': variant, 'scale': scale, 'baseline': baseline,
                'strata': 'cell_season_resolution' if resolution else 'cell_season',
                'group': group, 'threshold_umol_kg': threshold, 'profiles': int(mask.sum()),
                'positives': int(positive.sum()), 'floats': int(pd.Series(platform[mask]).nunique()),
                'matched_strata': int(both.sum()), 'matched_positives': int(pos_strata[both].sum()),
                'matched_negatives': int(neg_strata[both].sum()),
                'matched_positive_floats': positive_floats,
                'share_elevated_positive': share_positive, 'share_elevated_negative': share_negative,
                'share_elevated_negative_crude': share_crude,
                'difference_pp': 100 * (share_positive - share_negative),
                'difference_ci_low': 100 * np.nanpercentile(difference, 2.5) if estimable else np.nan,
                'difference_ci_high': 100 * np.nanpercentile(difference, 97.5) if estimable else np.nan,
                'relative_increase_pct': float(_local_eke_relative_increase(share_positive, share_negative)),
                'relative_increase_ci_low': relative_low if estimable else np.nan,
                'relative_increase_ci_high': relative_high if estimable else np.nan,
                'relative_draws_finite': finite, 'relative_draws_infinite': infinite,
                'relative_draws_undefined': undefined,
                'mh_or': odds_ratio,
                'or_ci_low': np.nanpercentile(boot[index, :, 0], 2.5) if estimable else np.nan,
                'or_ci_high': np.nanpercentile(boot[index, :, 0], 97.5) if estimable else np.nan,
                'bootstrap_draws': draws,
            })
        main = rows[-len(cases):]
        print(f'[local eke] {variant}: ' + '; '.join(
            f"{r['group']} ΔDO{r['threshold_umol_kg']:g} {r['relative_increase_pct']:+.1f}%" for r in main
            if r['group'] in ('Global', 'KE', 'Outside KE') and r['threshold_umol_kg'] == 35.0), flush=True)
    effects = pd.DataFrame(rows)
    if save_data:
        out_dir.mkdir(parents=True, exist_ok=True)
        effects.to_parquet(out_dir / 'argo_local_eke_effects.parquet', index=False)
        effects.to_csv(out_dir / 'argo_local_eke_effects.csv', index=False)
        print(f'[*] Argo local EKE effects saved to {out_dir}')
    return effects
