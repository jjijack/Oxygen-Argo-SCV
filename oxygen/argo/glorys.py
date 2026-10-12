"""Surface velocity fields and native-grid eddy kinetic energy."""

import numpy as np
import pandas as pd
from netCDF4 import Dataset
import os
from pathlib import Path
import glob
from scipy.interpolate import RegularGridInterpolator
from dask.distributed import Client, LocalCluster, as_completed
from tqdm.auto import tqdm

from oxygen.core import region as _region
from oxygen.argo.euler import _build_euler_grid_edges
from oxygen.core.config import Glorys_path, glorys_processed_root
from oxygen.core.geo import _normalize_lon_array
from oxygen.core.region import _region_lon_mask


def get_glorys_filepath(date) -> str:
    """Locate the daily velocity file for a given date."""

    nc_path = os.path.join(Glorys_path, date.strftime("%Y"), date.strftime("%m"), 'mercatorglorys12v1_gl12_mean_')
    nc_path += date.strftime("%Y%m%d")
    matches = glob.glob(nc_path + '_R*')
    if matches:
        if len(matches) > 1:
            raise RuntimeError(f"Multiple matching files found for {date.strftime('%Y-%m-%d')}: {matches}")
        nc_path = matches[0]
        return nc_path
    else:
        raise FileNotFoundError(f"No matching file found for {date.strftime('%Y-%m-%d')}.")


def build_glorys_eke_native_grid(
    start_year: int = 2002,
    end_year: int = 2022,
    *,
    depth: float | int = 0.0,
    dask_scheduler: str = 'processes',
    dask_workers: int | None = None,
    dask_memory_limit: str | None = None,
    dask_batch_size: int = 32,
    verbose: bool = True,
) -> dict:
    """Calculate time-mean surface EKE on the GLORYS grid."""

    if end_year < start_year:
        raise ValueError("end_year must be at least start_year")

    dates = pd.date_range(
        start=pd.Timestamp(year=int(start_year), month=1, day=1),
        end=pd.Timestamp(year=int(end_year), month=12, day=31),
        freq='D',
    )

    file_pairs = []
    missing = []
    for day in dates:
        try:
            file_pairs.append((day, get_glorys_filepath(day)))
        except FileNotFoundError:
            missing.append(day)
    if not file_pairs:
        raise FileNotFoundError("No GLORYS files found for EKE")
    if missing:
        print(f"[EKE] {len(missing)} unavailable days, starting {missing[0]:%Y-%m-%d}")

    with Dataset(file_pairs[0][1]) as ds:
        lon_raw = np.asarray(ds['longitude'][:], dtype=float)
        lat_raw = np.asarray(ds['latitude'][:], dtype=float)

    def _daily_stats(nc_path: str, target_depth: float):
        with Dataset(nc_path) as ds:
            k = np.argmin(np.abs(ds['depth'][:] - target_depth))
            u = np.asarray(np.ma.filled(ds['uo'][0, k], np.nan), dtype=float)
            v = np.asarray(np.ma.filled(ds['vo'][0, k], np.nan), dtype=float)
        valid = np.isfinite(u) & np.isfinite(v)
        if not valid.any():
            return None
        u, v = np.where(valid, u, 0.), np.where(valid, v, 0.)
        return u, v, u * u, v * v, valid

    sum_u = None
    sum_v = None
    sum_u2 = None
    sum_v2 = None
    count = None
    n_used = 0
    total_tasks = len(file_pairs)

    def _accumulate(item):
        nonlocal sum_u, sum_v, sum_u2, sum_v2, count, n_used
        if item is None:
            return
        su, sv, su2, sv2, cc = item
        if sum_u is None:
            sum_u = np.zeros_like(su, dtype=float)
            sum_v = np.zeros_like(sv, dtype=float)
            sum_u2 = np.zeros_like(su2, dtype=float)
            sum_v2 = np.zeros_like(sv2, dtype=float)
            count = np.zeros_like(cc, dtype=float)
        if su.shape != sum_u.shape:
            raise ValueError("Daily GLORYS velocity grids differ in shape.")
        sum_u += su
        sum_v += sv
        sum_u2 += su2
        sum_v2 += sv2
        count += cc
        n_used += 1

    depth_f = float(depth)
    batch_size = max(1, int(dask_batch_size))
    worker_count = int(dask_workers) if dask_workers is not None else max(1, (os.cpu_count() or 1))
    sched = str(dask_scheduler).lower()
    processes = (sched == 'processes')
    cluster = LocalCluster(
        n_workers=worker_count,
        threads_per_worker=1,
        processes=processes,
        memory_limit=dask_memory_limit or 'auto',
    )
    client = Client(cluster)
    pbar = tqdm(
        total=total_tasks,
        desc='EKE calculation',
        unit='day',
        dynamic_ncols=True,
        disable=not verbose,
    )
    try:
        for i in range(0, len(file_pairs), batch_size):
            batch = file_pairs[i:i + batch_size]
            futures = [client.submit(_daily_stats, path, depth_f) for _, path in batch]
            for fut in as_completed(futures):
                _accumulate(fut.result())
                pbar.update(1)
    finally:
        pbar.close()
        client.close()
        cluster.close()

    if sum_u is None or count is None:
        raise RuntimeError("No valid GLORYS velocity fields")

    with np.errstate(invalid='ignore', divide='ignore'):
        mean_u = np.where(count > 0, sum_u / count, np.nan)
        mean_v = np.where(count > 0, sum_v / count, np.nan)
        var_u = np.where(count > 0, sum_u2 / count - mean_u * mean_u, np.nan)
        var_v = np.where(count > 0, sum_v2 / count - mean_v * mean_v, np.nan)
        eke = 0.5 * (var_u + var_v)

    eke = np.where(eke >= 0, eke, np.nan)

    if verbose:
        print(
            f"[EKE] Native grid done: {start_year}-{end_year}, depth~{float(depth):g} m, "
            f"valid days={n_used}"
        )

    return {
        'lon': np.asarray(lon_raw, dtype=float),
        'lat': np.asarray(lat_raw, dtype=float),
        'eke': np.asarray(eke, dtype=float),
        'count': np.asarray(count, dtype=float),
        'meta': {
            'start_year': int(start_year),
            'end_year': int(end_year),
            'depth': float(depth),
            'n_days_used': int(n_used),
            'dask_scheduler': str(dask_scheduler),
            'dask_memory_limit': str(dask_memory_limit) if dask_memory_limit is not None else None,
        },
    }


def remap_glorys_eke_to_euler_grid(
    eke_native: dict,
    *,
    grid_step_deg: float = 1.0,
    method: str = 'linear',
) -> dict:
    """Average the native field over reporting cells."""

    lon_src = np.asarray(eke_native['lon'], dtype=float)
    lat_src = np.asarray(eke_native['lat'], dtype=float)
    eke_src = np.asarray(eke_native['eke'], dtype=float)

    if lon_src.ndim != 1 or lat_src.ndim != 1 or eke_src.ndim != 2:
        raise ValueError("Invalid EKE grid dimensions")
    if eke_src.shape != (lat_src.size, lon_src.size):
        raise ValueError("EKE must have shape (n_lat, n_lon)")

    lon_edges, lat_edges, grid_meta = _build_euler_grid_edges(grid_step_deg=grid_step_deg)
    lon_ref = float(grid_meta['lon_start_continuous'])
    crosses_dateline = bool(grid_meta['crosses_dateline'])

    lon_norm = _normalize_lon_array(lon_src)
    if crosses_dateline:
        lon_work = lon_norm.copy()
        lon_work[lon_work < lon_ref] += 360.0
    else:
        lon_work = lon_norm.copy()

    sort_idx = np.argsort(lon_work)
    lon_sorted = lon_work[sort_idx]
    eke_sorted = eke_src[:, sort_idx]

    lat_centers = 0.5 * (lat_edges[:-1] + lat_edges[1:])
    lon_centers = 0.5 * (lon_edges[:-1] + lon_edges[1:])
    tgt_lon_2d, tgt_lat_2d = np.meshgrid(lon_centers, lat_centers)

    interp = RegularGridInterpolator(
        (lat_src, lon_sorted),
        eke_sorted,
        method=method,
        bounds_error=False,
        fill_value=np.nan,
    )
    pts = np.column_stack([tgt_lat_2d.ravel(), tgt_lon_2d.ravel()])
    eke_grid = interp(pts).reshape(tgt_lat_2d.shape)

    lon_mask = _region_lon_mask(lon_centers, _region.lonmin, _region.lonmax)
    lat_mask = (lat_centers >= _region.latmin) & (lat_centers <= _region.latmax)
    region_mask = lat_mask[:, None] & lon_mask[None, :]
    eke_grid = np.where(region_mask, eke_grid, np.nan)

    return {
        'eke_grid': np.asarray(eke_grid, dtype=float),
        'grid': {
            'lon_edges': lon_edges,
            'lat_edges': lat_edges,
            **grid_meta,
        },
        'meta': {
            **eke_native.get('meta', {}),
            'grid_step_deg': float(grid_step_deg),
            'remap_method': str(method),
        },
    }


def export_glorys_eke_native_dask(
    start_year: int = 2002,
    end_year: int = 2022,
    *,
    depth: float | int = 0.0,
    output_path: str | Path | None = None,
    chunks: tuple[int, int] = (256, 256),
    dask_scheduler: str = 'processes',
    dask_workers: int | None = 8,
    dask_memory_limit: str | None = '6GB',
    dask_batch_size: int = 16,
    overwrite: bool = False,
    verbose: bool = True,
) -> str:
    """Write surface EKE and valid counts to a Zarr store."""

    if output_path is None:
        output_path = glorys_processed_root / 'eke.zarr'
    out_path = Path(output_path)
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"EKE store exists at {out_path}. Set overwrite=True to replace it.")

    native = build_glorys_eke_native_grid(
        start_year=start_year,
        end_year=end_year,
        depth=depth,
        dask_scheduler=dask_scheduler,
        dask_workers=dask_workers,
        dask_memory_limit=dask_memory_limit,
        dask_batch_size=dask_batch_size,
        verbose=verbose,
    )

    import zarr

    out_path.parent.mkdir(parents=True, exist_ok=True)
    root = zarr.open_group(out_path, mode='w')
    lon_arr = np.asarray(native['lon'], dtype=float)
    lat_arr = np.asarray(native['lat'], dtype=float)
    eke_arr = np.asarray(native['eke'], dtype=float)
    cnt_arr = np.asarray(native['count'], dtype=float)

    ds_lon = root.create_dataset('lon', shape=lon_arr.shape, dtype=lon_arr.dtype, chunks=(lon_arr.size,))
    ds_lat = root.create_dataset('lat', shape=lat_arr.shape, dtype=lat_arr.dtype, chunks=(lat_arr.size,))
    ds_eke = root.create_dataset('eke', shape=eke_arr.shape, dtype=eke_arr.dtype, chunks=chunks)
    ds_count = root.create_dataset('count', shape=cnt_arr.shape, dtype=cnt_arr.dtype, chunks=chunks)

    ds_lon[...] = lon_arr
    ds_lat[...] = lat_arr
    ds_eke[...] = eke_arr
    ds_count[...] = cnt_arr
    for key, val in native.get('meta', {}).items():
        root.attrs[str(key)] = val

    if verbose:
        print(f"[EKE] Saved native file: {out_path}")
    return str(out_path)


def load_glorys_eke_native(
    file_path: str | Path,
    *,
    include_count: bool = True,
) -> dict:
    """Read the native GLORYS grid, EKE and observation counts."""

    p = Path(file_path)
    if not p.exists():
        raise FileNotFoundError(
            f"Missing EKE store at {p}. Run the eke step first."
        )
    if not (p.is_dir() or p.suffix.lower() == '.zarr'):
        raise ValueError("Expected the native EKE Zarr directory")

    import zarr

    root = zarr.open_group(p, mode='r')
    meta = dict(root.attrs)
    result = {
        'lon': np.asarray(root['lon'], dtype=float),
        'lat': np.asarray(root['lat'], dtype=float),
        'eke': np.asarray(root['eke'], dtype=float),
        'meta': meta,
    }
    if include_count:
        result['count'] = np.asarray(root['count'], dtype=float)
    return result


def sample_glorys_eke_at_profiles(
    profiles: pd.DataFrame,
    *,
    lon_col: str = 'lon',
    lat_col: str = 'lat',
    eke_file_path: str | Path | None = None,
    output_col: str = 'mean_eke',
) -> pd.DataFrame:
    """Sample climatological EKE at each profile position."""

    missing = {lon_col, lat_col}.difference(profiles.columns)
    if missing:
        raise ValueError(f'Profile table missing coordinate columns: {sorted(missing)}')
    source = (
        Path(eke_file_path)
        if eke_file_path is not None
        else glorys_processed_root / 'eke.zarr'
    )
    native = load_glorys_eke_native(source, include_count=True)
    lon_grid = np.asarray(native['lon'], dtype=float)
    lat_grid = np.asarray(native['lat'], dtype=float)
    eke_grid = np.asarray(native['eke'], dtype=float)
    count_grid = np.asarray(native['count'], dtype=float)
    if eke_grid.shape != (lat_grid.size, lon_grid.size):
        raise ValueError('Native EKE grid shape does not match its coordinates.')

    lon_step = float(np.nanmedian(np.diff(lon_grid)))
    lat_step = float(np.nanmedian(np.diff(lat_grid)))
    if lon_step <= 0 or lat_step <= 0:
        raise ValueError('Native EKE coordinates must be monotonically increasing.')
    coordinate_tolerance = max(abs(lon_step), abs(lat_step)) * 2e-4
    if not (
        np.allclose(
            np.diff(lon_grid), lon_step, rtol=0.0, atol=coordinate_tolerance
        )
        and np.allclose(
            np.diff(lat_grid), lat_step, rtol=0.0, atol=coordinate_tolerance
        )
    ):
        raise ValueError('Native EKE coordinates must be regularly spaced.')
    query_lon_raw = pd.to_numeric(
        profiles[lon_col], errors='coerce'
    ).to_numpy(dtype=float)
    query_lon = (
        np.mod(query_lon_raw, 360.0)
        if float(np.nanmin(lon_grid)) >= 0.0
        else _normalize_lon_array(query_lon_raw)
    )
    query_lat = pd.to_numeric(
        profiles[lat_col], errors='coerce'
    ).to_numpy(dtype=float)
    valid = (
        np.isfinite(query_lon)
        & np.isfinite(query_lat)
        & (query_lat >= lat_grid[0] - lat_step / 2.0)
        & (query_lat <= lat_grid[-1] + lat_step / 2.0)
    )
    lon_index = np.zeros(len(profiles), dtype=int)
    lat_index = np.zeros(len(profiles), dtype=int)
    lon_index[valid] = np.mod(
        np.rint(
            (query_lon[valid] - lon_grid[0]) / lon_step
        ).astype(int),
        len(lon_grid),
    )
    lat_index[valid] = np.clip(
        np.rint(
            (query_lat[valid] - lat_grid[0]) / lat_step
        ).astype(int),
        0,
        len(lat_grid) - 1,
    )
    sampled = np.full(len(profiles), np.nan, dtype=float)
    sampled[valid] = eke_grid[lat_index[valid], lon_index[valid]]
    sampled_count = count_grid[lat_index[valid], lon_index[valid]]
    sampled[np.flatnonzero(valid)[
        ~np.isfinite(sampled_count) | (sampled_count <= 0)
    ]] = np.nan

    result = profiles.copy()
    result[output_col] = sampled
    return result
