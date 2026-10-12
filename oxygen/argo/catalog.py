"""Build the geographic index, sampling eligibility and peak tables in one pass."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from oxygen.argo.argo_io import load_argo_data
from oxygen.core import region
from oxygen.core.config import _scv_matched_control_config
from oxygen.core.detection import (
    DetectionConfig,
    _do_native_peak_candidates,
    _prepare_do_profile_for_detection,
)


def _annual_profiles(args):
    year, data_dir, config, bounds = args
    raw = load_argo_data(year, data_dir)
    west, east, south, north = bounds
    valid = raw.Longitude.notna() & raw.Latitude.between(south, north)
    valid &= region._region_lon_mask(raw.Longitude.to_numpy(), west, east)
    frame = raw.loc[valid]
    # EKE strata use the original sampling distribution. Pairing uses cleaned depths below.
    groups = frame.groupby('Profile_number', sort=False)
    profiles = groups.agg(year=('Year', 'first'), month=('Month', 'first'), day=('Day', 'first'),
                          lon=('Longitude', 'first'), lat=('Latitude', 'first'),
                          platform_number=('Platform_number', 'first'))
    profiles['date'] = pd.to_datetime(profiles[['year', 'month', 'day']])
    profiles['basin'] = [region._residual_basin_of(float(y), float(x))
                         for y, x in zip(profiles.lat, profiles.lon)]
    profiles['is_ke'] = profiles.lon.between(140, 170) & profiles.lat.between(25, 45)
    deep = frame.Depth.ge(config.anomaly_min_depth)
    settings = _scv_matched_control_config()
    for name, fields in [('do', ['DO']), ('ts', ['Temperature', 'Salinity'])]:
        usable = frame.Depth.notna() & frame[fields].notna().all(axis=1)
        depths = frame.loc[usable].groupby('Profile_number').Depth
        profiles[f'{name}_min_depth_m'] = depths.min()
        profiles[f'{name}_max_depth_m'] = depths.max()
        counts = (usable & deep).groupby(frame.Profile_number).sum()
        profiles[f'{name}_evaluable'] = counts.ge(settings[f'min_{name}_levels_below_gate'])
    profiles['mccoy_eligible_proxy'] = profiles.do_evaluable & profiles.ts_evaluable
    records = []
    for number, cast in groups:
        clean, qc = _prepare_do_profile_for_detection(cast, config)
        row = {field: qc[field] for field in (
            'detector_preprocessed', 'preprocess_reason', 'collision_pairs', 'collision_levels', 'spike_levels')}
        row.update(Profile_number=number, n_search_layer_levels=0, clean_min_depth_m=np.nan,
                   clean_max_depth_m=np.nan, depth=np.nan, delta_do=np.nan)
        if clean is not None:
            depth = clean.Depth.to_numpy(float)
            row.update(clean_min_depth_m=depth.min(), clean_max_depth_m=depth.max(),
                       n_search_layer_levels=int(((depth >= config.anomaly_min_depth)
                                                  & (depth <= config.anomaly_max_depth)).sum()))
            peaks = _do_native_peak_candidates(depth, clean.DO.to_numpy(float), config)
            if peaks:
                best = max(peaks, key=lambda peak: peak['delta_do'])
                row.update(depth=best['depth'], delta_do=best['delta_do'])
        records.append(row)
    print(f'{year}: {len(profiles)} located profiles', flush=True)
    if not records:
        return pd.DataFrame()
    return profiles.join(pd.DataFrame(records).set_index('Profile_number')).reset_index()


def _peak_path(config, start, end, slug):
    return config.output_dir('argo_do_peaks', slug) / f'anomalies_{start}_{end}_{config.file_stem()}.parquet'


def build_argo_profile_eligibility_table(*, baseline_start_year=2002, baseline_end_year=2023,
                                         anomaly_min_depth=300., argo_data_dir=None, output_dir=None,
                                         force=False, save_data=True, workers=4, thresholds=(20., 35., 50.)):
    """Index all located profiles, including those without usable oxygen.

    Each threshold uses the profile's largest peak amplitude (ΔDO).
    """
    slug = region._current_region_key()
    config = DetectionConfig(anomaly_min_depth=anomaly_min_depth, do_threshold=min(thresholds))
    folder = Path(output_dir) if output_dir else config.output_dir('scv_matched_control', slug)
    first, last = baseline_start_year, baseline_end_year
    path = folder / f'eligibility_{first}_{last}_{anomaly_min_depth:g}m.parquet'
    peak_paths = {t: _peak_path(replace(config, do_threshold=t), first, last, slug) for t in thresholds}
    if not force and path.is_file() and all(file.is_file() for file in peak_paths.values()):
        return pd.read_parquet(path)
    bounds = (region.lonmin, region.lonmax, region.latmin, region.latmax)
    tasks = [(y, argo_data_dir, config, bounds) for y in range(first, last + 1)]
    if workers == 1:
        annual = list(map(_annual_profiles, tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            annual = list(pool.map(_annual_profiles, tasks))
    data = pd.concat(annual, ignore_index=True)
    if data.Profile_number.duplicated().any():
        raise ValueError('Profile identifiers must be unique across years.')
    fields = {'year': 'Year', 'month': 'Month', 'day': 'Day', 'lon': 'Longitude',
              'lat': 'Latitude', 'platform_number': 'Platform_number'}
    table = data.drop(columns=['delta_do', 'depth'])
    table['minimum_depth_m'] = anomaly_min_depth
    if save_data:
        stats = region._shared_output_dir('statistics', slug)
        stats.mkdir(exist_ok=True, parents=True)
        index = data.rename(columns=fields)
        cols = ['Profile_number', 'Longitude', 'Latitude', 'Year', 'Month', 'Day', 'date']
        index[cols].to_parquet(stats / f'all_region_argo_{first}_{last}.parquet', index=False)
        for threshold, destination in peak_paths.items():
            destination.parent.mkdir(parents=True, exist_ok=True)
            peaks = index.loc[index.delta_do.ge(threshold), cols + ['Platform_number', 'depth', 'delta_do']]
            peaks.to_parquet(destination, index=False)
        folder.mkdir(parents=True, exist_ok=True)
        table.to_parquet(path, index=False)
    return table


def _do_threshold_anomaly_lookup(thresholds, *, start_year, end_year, anomaly_min_depth, region_slug):
    """Return the peak position and amplitude at each threshold."""
    lookups, paths = {}, {}
    for threshold in thresholds:
        cfg = DetectionConfig(do_threshold=float(threshold), anomaly_min_depth=anomaly_min_depth)
        path = _peak_path(cfg, start_year, end_year, region_slug)
        frame = pd.read_parquet(path, columns=['Profile_number', 'delta_do', 'depth'])
        lookups[threshold] = frame.set_index('Profile_number', verify_integrity=True)
        paths[threshold] = path
    return lookups, paths
