"""Match each Argo profile to the nearest daily META center in effective radii."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from netCDF4 import Dataset
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from oxygen.core.config import META_root_path, _PATHS_CFG
from oxygen.core.detection import _format_detection_value
from oxygen.core.geo import _spherical_unit_vectors, great_circle_distance_m
from oxygen.core.region import _current_region_key, _shared_output_dir


def export_meta_centers():
    """Read four META3.2 DT allsat trajectory files, using only daily center data."""
    folder = Path(_PATHS_CFG['paths']['META_tracks_root']) / _current_region_key()
    folder.mkdir(parents=True, exist_ok=True)
    for prefix, polarity in [('ac', 'Anticyclonic'), ('c', 'Cyclonic')]:
        for duration in ('short', 'long'):
            name = f'META3.2_DT_allsat_{polarity}_{duration}_19930101_20220209.nc'
            with Dataset(META_root_path / name) as ds:
                times = ds['time']
                if not times.units.startswith('days since 1950-01-01'):
                    raise ValueError(f'Unexpected META time units: {times.units}')
                data = pd.DataFrame({
                    'track_id': np.asarray(ds['track'][:], dtype=np.int64),
                    'time': pd.to_datetime(times[:].astype('int64'), origin='1950-01-01', unit='D'),
                    'center_lon': np.asarray(ds['longitude'][:], dtype=float),
                    'center_lat': np.asarray(ds['latitude'][:], dtype=float),
                    'radius': np.asarray(ds['effective_radius'][:], dtype=float),
                })
            kind = prefix + duration[0]
            data.sort_values('time', kind='stable', inplace=True)
            data.to_parquet(folder / f'{kind}_daily.parquet', index=False, row_group_size=250000)
            print(f'{name}: {len(data)} daily observations', flush=True)
            del data


def _meta_daily_catalog_bounds(paths: list[Path]) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Find dates covered by all four META series."""
    starts: list[pd.Timestamp] = []
    ends: list[pd.Timestamp] = []
    for path in paths:
        parquet = pq.ParquetFile(path)
        names = parquet.schema.names
        if 'time' not in names:
            raise ValueError(f'META daily parquet lacks time: {path}')
        time_index = names.index('time')
        path_starts: list[pd.Timestamp] = []
        path_ends: list[pd.Timestamp] = []
        for row_group in range(parquet.num_row_groups):
            stats = parquet.metadata.row_group(row_group).column(
                time_index
            ).statistics
            if stats is not None and stats.has_min_max:
                path_starts.append(pd.Timestamp(stats.min))
                path_ends.append(pd.Timestamp(stats.max))
        if not path_starts:
            raise ValueError(
                f'META daily parquet has no usable time statistics: {path}'
            )
        starts.append(min(path_starts))
        ends.append(max(path_ends))
    return max(starts), min(ends)


def _argo_meta_radius_distance_year_worker(args: tuple) -> pd.DataFrame:
    """Use a spherical tree to shortlist daily centers before scaling each distance by radius."""
    (
        year,
        baseline_path,
        daily_paths,
        search_max_radius_factor,
        catalog_start,
        catalog_end,
    ) = args
    baseline = pd.read_parquet(
        baseline_path,
        columns=[
            'Profile_number', 'Longitude', 'Latitude',
            'Year', 'Month', 'Day', 'date',
        ],
        filters=[('Year', '==', int(year))],
    ).copy()
    baseline['date'] = pd.to_datetime(
        baseline['date'], errors='coerce'
    ).dt.normalize()
    if baseline.empty:
        return baseline.assign(
            meta_catalog_covered=pd.Series(dtype=bool),
            nearest_meta_radius_ratio=pd.Series(dtype=float),
            nearest_meta_distance_m=pd.Series(dtype=float),
            nearest_meta_radius_m=pd.Series(dtype=float),
            nearest_meta_track_id=pd.Series(dtype='Int64'),
            nearest_meta_kind=pd.Series(dtype=object),
        )
    if baseline['Profile_number'].duplicated().any():
        raise ValueError(f'Year {year} baseline has duplicate Profile_number.')
    invalid_baseline = (
        pd.to_numeric(baseline['Longitude'], errors='coerce').isna()
        | pd.to_numeric(baseline['Latitude'], errors='coerce').isna()
        | baseline['date'].isna()
    )
    if invalid_baseline.any():
        raise ValueError(
            f'Year {year} baseline has {int(invalid_baseline.sum())} '
            'profiles with invalid date or coordinates.'
        )

    start = pd.Timestamp(year=int(year), month=1, day=1)
    end = pd.Timestamp(year=int(year) + 1, month=1, day=1)
    eddy_parts: list[pd.DataFrame] = []
    for kind, path_string in daily_paths:
        path = Path(path_string)
        eddies = pd.read_parquet(
            path,
            columns=[
                'track_id', 'time', 'center_lon', 'center_lat', 'radius',
            ],
            filters=[('time', '>=', start), ('time', '<', end)],
        )
        if eddies.empty:
            continue
        eddies['kind'] = str(kind).upper()
        eddies['date'] = pd.to_datetime(
            eddies['time'], errors='coerce'
        ).dt.normalize()
        for column in ('center_lon', 'center_lat', 'radius'):
            eddies[column] = pd.to_numeric(
                eddies[column], errors='coerce'
            )
        eddies = eddies[
            eddies['date'].notna()
            & eddies['center_lon'].notna()
            & eddies['center_lat'].notna()
            & eddies['radius'].gt(0)
        ].copy()
        eddy_parts.append(eddies)
    eddy_table = (
        pd.concat(eddy_parts, ignore_index=True)
        if eddy_parts
        else pd.DataFrame()
    )
    eddy_by_date = (
        {date: frame for date, frame in eddy_table.groupby('date', sort=False)}
        if not eddy_table.empty
        else {}
    )

    baseline = baseline.reset_index(drop=True)
    n_profiles = len(baseline)
    nearest_ratio = np.full(n_profiles, np.nan, dtype=float)
    nearest_distance = np.full(n_profiles, np.nan, dtype=float)
    nearest_radius = np.full(n_profiles, np.nan, dtype=float)
    nearest_track = np.full(n_profiles, np.nan, dtype=float)
    nearest_kind = np.full(n_profiles, None, dtype=object)
    profile_vectors = _spherical_unit_vectors(
        baseline['Longitude'], baseline['Latitude']
    )
    for date, profiles_on_date in baseline.groupby('date', sort=False):
        eddies_on_date = eddy_by_date.get(date)
        if eddies_on_date is None or eddies_on_date.empty:
            continue
        eddy_vectors = _spherical_unit_vectors(
            eddies_on_date['center_lon'],
            eddies_on_date['center_lat'],
        )
        tree = cKDTree(eddy_vectors)
        max_search_m = (
            float(search_max_radius_factor)
            * float(eddies_on_date['radius'].max())
            * 1.05
        )
        chord_radius = 2.0 * np.sin(
            min(max_search_m / 6371000.0, np.pi) / 2.0
        )
        for profile_index in profiles_on_date.index:
            candidates = tree.query_ball_point(
                profile_vectors[profile_index], chord_radius
            )
            if not candidates:
                continue
            candidate_eddies = eddies_on_date.iloc[candidates]
            count = len(candidate_eddies)
            distances = great_circle_distance_m(
                np.full(count, float(baseline.at[profile_index, 'Longitude'])),
                np.full(count, float(baseline.at[profile_index, 'Latitude'])),
                candidate_eddies['center_lon'].to_numpy(dtype=float),
                candidate_eddies['center_lat'].to_numpy(dtype=float),
            )
            ratios = (
                np.asarray(distances, dtype=float)
                / candidate_eddies['radius'].to_numpy(dtype=float)
            )
            if not np.isfinite(ratios).any():
                continue
            nearest_local = int(np.nanargmin(ratios))
            ratio = float(ratios[nearest_local])
            if ratio > float(search_max_radius_factor):
                continue
            nearest_row = candidate_eddies.iloc[nearest_local]
            nearest_ratio[profile_index] = ratio
            nearest_distance[profile_index] = float(
                np.asarray(distances, dtype=float)[nearest_local]
            )
            nearest_radius[profile_index] = float(nearest_row['radius'])
            nearest_track[profile_index] = float(nearest_row['track_id'])
            nearest_kind[profile_index] = str(nearest_row['kind'])

    baseline['meta_catalog_covered'] = baseline['date'].between(
        pd.Timestamp(catalog_start), pd.Timestamp(catalog_end)
    )
    baseline['nearest_meta_radius_ratio'] = nearest_ratio
    baseline['nearest_meta_distance_m'] = nearest_distance
    baseline['nearest_meta_radius_m'] = nearest_radius
    baseline['nearest_meta_track_id'] = pd.Series(
        nearest_track, dtype='Int64'
    )
    baseline['nearest_meta_kind'] = nearest_kind
    return baseline


def build_argo_meta_radius_distance_table(
    start_year: int = 2002,
    end_year: int = 2023,
    *,
    search_max_radius_factor: float = 2.0,
    eddy_kinds: tuple[str, ...] | list[str] = ('acs', 'acl', 'cs', 'cl'),
    baseline_path: str | Path | None = None,
    meta_tracks_root: str | Path | None = None,
    output_dir: str | Path | None = None,
    num_workers: int | None = None,
    force: bool = False,
    save_data: bool = True,
) -> pd.DataFrame:
    """Keep the smallest center distance divided by each eddy's own radius."""
    slug = _current_region_key()
    stats = _shared_output_dir('statistics', slug)
    out_dir = Path(output_dir) if output_dir else stats
    tag = _format_detection_value(search_max_radius_factor)
    dest = out_dir / f'argo_meta_radius_distance_{start_year}_{end_year}_max{tag}x.parquet'
    if dest.exists() and not force:
        return pd.read_parquet(dest)
    index = Path(baseline_path) if baseline_path else stats / f'all_region_argo_{start_year}_{end_year}.parquet'
    root = Path(meta_tracks_root or _PATHS_CFG['paths']['META_tracks_root']) / slug
    daily = [(kind, root / f'{kind}_daily.parquet') for kind in eddy_kinds]
    start, end = _meta_daily_catalog_bounds([path for _, path in daily])
    tasks = [(year, index, daily, search_max_radius_factor, start, end)
             for year in range(start_year, end_year + 1)]
    if num_workers == 1:
        frames = list(map(_argo_meta_radius_distance_year_worker, tasks))
    else:
        with ProcessPoolExecutor(max_workers=num_workers or 4) as pool:
            frames = list(pool.map(_argo_meta_radius_distance_year_worker, tasks))
    table = pd.concat(frames, ignore_index=True).sort_values(['Year', 'Month', 'Day', 'Profile_number'])
    table['search_max_radius_factor'] = search_max_radius_factor
    table['meta_catalog_start'] = start
    table['meta_catalog_end'] = end
    if save_data:
        out_dir.mkdir(exist_ok=True, parents=True)
        table.to_parquet(dest, index=False)
    return table.reset_index(drop=True)
