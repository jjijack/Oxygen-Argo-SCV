"""Link McCoy catalog rows to individual casts by float, date and position."""

from pathlib import Path

import gsw
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from oxygen.core.config import _PROC_CFG, _mccoy_scv_csv, argo_path
from oxygen.core.geo import _minimal_lon_diff_deg
from oxygen.core.region import _current_region_key, _shared_output_dir, _residual_basin_of


_scv_identity_match_days = int(
    _PROC_CFG.get('processing', {}).get('scv_profile_identity', {}).get('match_days', 5)
)


def _catalog_decimal_places(value) -> int:
    """Read the precision of a coordinate from the original catalog text."""
    text = str(value).strip()
    if not text or text.lower() in {'nan', 'none'}:
        return 0
    if 'e' in text.lower():
        return 6
    return len(text.split('.', 1)[1]) if '.' in text else 0


def _read_scv_identity_catalog(path: Path) -> pd.DataFrame:
    """Retain coordinate precision and row identity before numeric conversion."""
    raw = pd.read_csv(path, dtype=str)
    catalog = raw.copy()
    catalog['catalog_row_id'] = np.arange(len(catalog), dtype=int)
    for column in ('ID', 'Platform', 'Cycle', 'Longitude', 'Latitude',
                   'Core_Pressure', 'Shallow_Pressure', 'Deep_Pressure'):
        catalog[column] = pd.to_numeric(catalog[column], errors='coerce')
    catalog['Platform'] = catalog['Platform'].astype('Int64')
    catalog['catalog_date'] = pd.to_datetime(
        catalog['Cycle_ISO_DateTime_UTC'], errors='coerce', utc=True
    ).dt.tz_localize(None)
    catalog['lon_decimals'] = raw['Longitude'].map(_catalog_decimal_places)
    catalog['lat_decimals'] = raw['Latitude'].map(_catalog_decimal_places)
    return catalog


def _scv_identity_profile_index(argo_data_dir: Path, start_year: int, end_year: int) -> pd.DataFrame:
    """Index annual casts independently of oxygen availability."""
    columns = ['Profile_number', 'Platform_number', 'Year', 'Month', 'Day', 'Longitude', 'Latitude']
    frames = []
    for year in range(int(start_year), int(end_year) + 1):
        path = Path(argo_data_dir) / f'Argo{year}.parquet'
        frame = pq.read_table(path, columns=columns).to_pandas()
        frames.append(frame.groupby('Profile_number', as_index=False, sort=False).first())
    if not frames:
        raise FileNotFoundError(f'No Argo identity records in {argo_data_dir} for {start_year}–{end_year}.')
    index = pd.concat(frames, ignore_index=True)
    for column in ('Profile_number', 'Platform_number'):
        index[column] = pd.to_numeric(index[column], errors='coerce').astype('Int64')
    index['profile_date'] = pd.to_datetime(
        {
            'year': pd.to_numeric(index['Year'], errors='coerce'),
            'month': pd.to_numeric(index['Month'], errors='coerce'),
            'day': pd.to_numeric(index['Day'], errors='coerce'),
        },
        errors='coerce',
    )
    return index.drop_duplicates('Profile_number', keep='first').reset_index(drop=True)


def _scv_link_path(region_slug: str) -> Path:
    return _shared_output_dir('scv_profile_identity', region_slug) / 'scv_identity_anchors.parquet'


def _scv_identity_links(
    index: pd.DataFrame, catalog: pd.DataFrame, match_days: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Resolve one-to-one same-day matches at catalog precision. Other dates are diagnostic only."""
    if match_days < 0:
        raise ValueError('match_days must be non-negative')
    fields = ['catalog_row_id', 'ID', 'Platform', 'Cycle', 'catalog_date', 'Longitude',
              'Latitude', 'lon_decimals', 'lat_decimals', 'Core_Pressure', 'SCV_Type']
    entries = catalog[fields].rename(columns={
        'ID': 'catalog_id', 'Platform': 'catalog_platform', 'Cycle': 'catalog_cycle',
        'Longitude': 'catalog_lon', 'Latitude': 'catalog_lat',
        'Core_Pressure': 'mccoy_core_pressure_db', 'SCV_Type': 'scv_type',
    })
    profiles = index.dropna(subset=['Profile_number', 'Platform_number', 'profile_date'])
    pairs = entries.dropna(subset=['catalog_platform']).merge(
        profiles, left_on='catalog_platform', right_on='Platform_number', how='inner')
    days = (pairs['profile_date'] - pairs['catalog_date'].dt.normalize()).dt.days
    pairs = pairs.loc[days.abs().le(match_days)].copy()
    pairs['calendar_day_delta'] = days.loc[pairs.index].astype(int)
    pairs['same_calendar_date'] = pairs['calendar_day_delta'].eq(0)
    for axis, col in [('lon', 'Longitude'), ('lat', 'Latitude')]:
        digits = pairs[f'{axis}_decimals']
        for source, name in [(col, 'profile'), (f'catalog_{axis}', 'catalog')]:
            pairs[f'{name}_{axis}_rounded'] = [
                round(float(value), int(n)) if pd.notna(value) else np.nan
                for value, n in zip(pairs[source], digits)
            ]
    pairs['coordinate_precision_match'] = (
        (_minimal_lon_diff_deg(pairs['profile_lon_rounded'], pairs['catalog_lon_rounded']) == 0)
        & pairs['profile_lat_rounded'].eq(pairs['catalog_lat_rounded'])
    )
    pairs['metadata_exact'] = pairs['same_calendar_date'] & pairs['coordinate_precision_match']
    exact = pairs.loc[pairs['metadata_exact']]

    unique = ~exact.duplicated('catalog_row_id', keep=False) & ~exact.duplicated('Profile_number', keep=False)
    anchors = exact.loc[unique, [
        'catalog_row_id', 'catalog_id', 'catalog_platform', 'catalog_cycle', 'Profile_number',
        'Year', 'profile_date', 'Longitude', 'Latitude', 'mccoy_core_pressure_db', 'scv_type',
    ]].rename(columns={
        'Profile_number': 'profile_number', 'Year': 'year', 'profile_date': 'date',
        'Longitude': 'lon', 'Latitude': 'lat',
    }).reset_index(drop=True)
    anchors['profile_number'] = anchors['profile_number'].astype(int)
    anchors['basin'] = [_residual_basin_of(float(lat), float(lon))
                        for lat, lon in zip(anchors['lat'], anchors['lon'])]

    counts = pairs.groupby('catalog_row_id').agg(
        n_candidate_profile_numbers=('Profile_number', 'nunique'),
        n_same_day=('same_calendar_date', 'sum'), n_exact=('metadata_exact', 'sum'))
    summary = entries.join(counts, on='catalog_row_id')
    summary[counts.columns] = summary[counts.columns].fillna(0).astype(int)
    selected = anchors.set_index('catalog_row_id')['profile_number'].astype('Int64')
    status = summary[['catalog_row_id', 'catalog_id']].rename(columns={'catalog_row_id': 'original_catalog_row_id'})
    status['current_profile_number'] = status['original_catalog_row_id'].map(selected)
    status['current_date_position_status'] = np.select(
        [status['current_profile_number'].notna(), summary['n_exact'].gt(0),
         summary['n_same_day'].gt(0), summary['n_candidate_profile_numbers'].gt(0)],
        ['metadata-supported', 'ambiguous-exact', 'position-mismatch', 'no-same-day'],
        default='no-window-candidate')
    return pairs.reset_index(drop=True), summary, status, anchors


def audit_scv_profile_identity(
    mccoy_csv: str | Path | None = None,
    argo_data_dir: str | Path | None = None,
    start_year: int = 2002,
    end_year: int = 2023,
    match_days: int = _scv_identity_match_days,
    output_dir: str | Path | None = None,
    save_data: bool = True,
) -> dict:
    """Keep an outcome for every catalog record, including ambiguous and unmatched casts."""

    catalog = _read_scv_identity_catalog(Path(mccoy_csv) if mccoy_csv is not None else _mccoy_scv_csv)
    index = _scv_identity_profile_index(Path(argo_data_dir) if argo_data_dir is not None else argo_path,
                                        start_year, end_year)
    pairs, summary, status, anchors = _scv_identity_links(index, catalog, int(match_days))
    out_dir = Path(output_dir) if output_dir is not None else _shared_output_dir('scv_profile_identity')
    tables = dict(candidates=pairs, summary=summary, adjudication=status, anchors=anchors)
    if save_data:
        out_dir.mkdir(exist_ok=True, parents=True)
        for name, frame in tables.items():
            frame.to_parquet(out_dir / f'scv_identity_{name}.parquet', index=False)
    counts = status['current_date_position_status'].value_counts().to_dict()
    print(f'[SCV identity] {len(anchors)} unique links from {len(catalog)} catalog records')
    return {**tables, 'status_counts': counts, 'output_dir': out_dir}


def load_scv_profile_identity(output_dir: str | Path | None = None) -> dict:
    """Read the full identity audit and the unique links."""

    out_dir = Path(output_dir) if output_dir is not None else _shared_output_dir('scv_profile_identity')
    return {key: pd.read_parquet(out_dir / f'scv_identity_{key}.parquet')
            for key in ('anchors', 'candidates', 'summary', 'adjudication')}


def _scv_anchor_lens_records(anchor_profiles) -> pd.DataFrame:
    """Recover the original catalog row and convert pressures to depths at catalog latitude."""
    anchors = pd.read_parquet(_scv_link_path(_current_region_key()), columns=['profile_number', 'catalog_row_id'])
    row_ids = anchors.set_index('profile_number', verify_integrity=True)['catalog_row_id']
    catalog = _read_scv_identity_catalog(_mccoy_scv_csv).set_index('catalog_row_id')
    records = catalog.loc[row_ids.loc[[int(pn) for pn in anchor_profiles]].astype(int).to_numpy()]
    lat = records['Latitude'].astype(float).to_numpy()
    return pd.DataFrame({
        'anchor_profile_number': [int(pn) for pn in anchor_profiles],
        'mccoy_platform': records['Platform'].astype(int).to_numpy(),
        'mccoy_cycle': records['Cycle'].astype(int).to_numpy(),
        'mccoy_scv_type': records['SCV_Type'].astype(str).to_numpy(),
        'core_pressure_db': records['Core_Pressure'].astype(float).to_numpy(),
        'core_depth_m': -gsw.z_from_p(records['Core_Pressure'].astype(float).to_numpy(), lat),
        'lens_top_depth_m': -gsw.z_from_p(records['Shallow_Pressure'].astype(float).to_numpy(), lat),
        'lens_bottom_depth_m': -gsw.z_from_p(records['Deep_Pressure'].astype(float).to_numpy(), lat),
        'mccoy_core_density': records['Core_Density'].astype(float).to_numpy(),
        'mccoy_shallow_density': records['Shallow_Density'].astype(float).to_numpy(),
        'mccoy_deep_density': records['Deep_Density'].astype(float).to_numpy(),
    })
