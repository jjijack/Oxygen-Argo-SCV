"""SCV hydrographic analogs and winter surface-water matching."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from oxygen.argo.scv.effects import _scv_core_ts_support, _scv_queue_profile_columns
from oxygen.argo.scv.identity import _scv_anchor_lens_records
from oxygen.argo.woa import (
    _cos_weighted_abs_lat,
    _cos_weighted_mean_lon,
    _woa23_basin_domains,
    _woa23_on_isopycnal,
    _woa23_surface_months,
    _woa23_value_at,
    _woa23_watermass_fields,
)
from oxygen.core.config import _PROC_CFG, _scv_matched_control_config
from oxygen.core.detection import DetectionConfig
from oxygen.core.geo import great_circle_distance_m
from oxygen.core.region import _current_region_key, _residual_basin_of
from oxygen.core.stats import _platform_bootstrap, _stable_analysis_seed


def _scv_watermass_config() -> dict:
    return _PROC_CFG['processing']['scv_watermass']


def calculate_scv_isopycnal_analog(
    contrast_dir: str | Path | None = None,
    woa_root: str | Path | None = None,
    output_dir: str | Path | None = None,
    save_data: bool = True,
) -> dict:
    """Locate climatological water with similar hydrography at core density.

    Each variant uses the same controls for observed and expected contrasts,
    requiring both oxygen and AOU in the observations and WOA23.
    """

    wm_cfg = _scv_watermass_config()
    match_cfg = _scv_matched_control_config()
    draws, base_seed = int(match_cfg['bootstrap_iterations']), int(match_cfg['random_seed'])
    region_slug = _current_region_key()
    cfg = DetectionConfig()
    source = (Path(contrast_dir) if contrast_dir is not None
              else cfg.output_dir('scv_core_oxygen_contrast', region_slug))
    contrast = pd.read_parquet(source / 'scv_core_oxygen_contrast_sets.parquet').set_index('match_set_id')
    observed_members = pd.read_parquet(source / 'scv_core_oxygen_contrast_members.parquet')
    tolerance, cells_k = float(wm_cfg['analog_spice_tolerance']), int(wm_cfg['analog_cells'])
    variants = [('analog', tolerance, cells_k)]
    for t, k in wm_cfg['analog_sensitivity']:
        name = '_'.join(['analog'] + ([f'tol{float(t):.2f}'] if float(t) != tolerance else [])
                        + ([f'k{int(k)}'] if int(k) != cells_k else []))
        variants.append((name, float(t), int(k)))
    radius_m = float(wm_cfg['regression_radius_km']) * 1e3
    min_cells = int(wm_cfg['regression_min_cells'])

    fields = _woa23_watermass_fields(woa_root)
    lat, lon = fields['lat'], fields['lon']
    lat2d, lon2d = np.meshgrid(lat, lon, indexing='ij')
    domains = _woa23_basin_domains(lat, lon)

    member_rows = []
    observed_members = observed_members[np.isfinite(observed_members[['spice', 'do', 'aou']]).all(axis=1)]
    for (set_id, location), group in observed_members.groupby(['match_set_id', 'location'], sort=True):
        if not group['role'].eq('anchor').any():
            continue
        info = contrast.loc[set_id]
        anchor = group[group['role'] == 'anchor'].iloc[0]
        surface = _woa23_on_isopycnal(fields, float(anchor['target_sigma0']))
        domain = (domains[info['basin']] & (np.sign(lat2d) == np.sign(anchor['lat']))
                  & np.isfinite(surface['spice']) & np.isfinite(surface['o2']) & np.isfinite(surface['aou']))
        cell_lat, cell_lon = lat2d[domain], lon2d[domain]
        cell = {name: surface[name][domain] for name in ('spice', 'o2', 'aou', 'depth')}
        near = great_circle_distance_m(cell_lon, cell_lat, float(anchor['lon']), float(anchor['lat'])) <= radius_m
        fit = ({var: np.polyfit(cell['spice'][near], cell[var][near], 1) for var in ('o2', 'aou')}
               if near.sum() >= min_cells and np.ptp(cell['spice'][near]) > tolerance else {})
        for member in group.itertuples():
            base = {'match_set_id': set_id, 'location': location, 'role': member.role,
                    'profile_number': member.profile_number, 'lon': member.lon, 'lat': member.lat,
                    'target_sigma0': member.target_sigma0, 'spice': member.spice, 'do': member.do, 'aou': member.aou}
            member_rows.append({**base, 'variant': 'positional',
                                'o2_expected': _woa23_value_at(surface['o2'], lat, lon, member.lat, member.lon),
                                'aou_expected': _woa23_value_at(surface['aou'], lat, lon, member.lat, member.lon),
                                'spice_expected': _woa23_value_at(surface['spice'], lat, lon, member.lat, member.lon)})
            distance_km = great_circle_distance_m(cell_lon, cell_lat, float(member.lon), float(member.lat)) / 1e3
            for name, t, k in variants:
                candidates = np.flatnonzero(np.abs(cell['spice'] - member.spice) <= t)
                if not candidates.size:
                    continue
                best = candidates[np.argsort(distance_km[candidates])[:k]]
                # Average unit vectors so that points on either side of 180° stay together.
                unit_vectors = np.exp(1j * np.deg2rad(cell_lon[best]))
                mean_lon = np.rad2deg(np.angle(unit_vectors.mean()))
                member_rows.append({
                    **base, 'variant': name, 'o2_expected': cell['o2'][best].mean(),
                    'aou_expected': cell['aou'][best].mean(), 'spice_expected': cell['spice'][best].mean(),
                    'analog_lat': cell_lat[best].mean(),
                    'analog_lon': float(mean_lon),
                    'analog_distance_km': float(np.median(distance_km[best])),
                    'analog_depth_m': cell['depth'][best].mean(), 'candidate_cells': int(candidates.size),
                })
            if fit:
                member_rows.append({**base, 'variant': 'regression',
                                    'o2_expected': float(np.polyval(fit['o2'], member.spice)),
                                    'aou_expected': float(np.polyval(fit['aou'], member.spice))})
    members = pd.DataFrame(member_rows)

    set_rows = []
    for (set_id, location, variant), group in members.groupby(['match_set_id', 'location', 'variant'], sort=True):
        info = contrast.loc[set_id]
        suffix = 'isopycnal' if location == 'core' else 'peak'
        group = group.loc[np.isfinite(group['o2_expected']) & np.isfinite(group['aou_expected'])]
        anchor = group[group['role'] == 'anchor']
        controls = group[group['role'] == 'control']
        row = {'match_set_id': set_id, 'location': location, 'variant': variant, 'type': info['type'],
               'region': info['region'], 'basin': info['basin'],
               'anchor_platform_number': int(info['anchor_platform_number']),
               'anchor_lon': float(info['lon']), 'anchor_lat': float(info['lat']),
               'sigma0': float(info['sigma0_core'] if location == 'core' else info['sigma0_peak']),
               'n_controls_with_estimate': len(controls)}
        for var in ('do', 'aou', 'spice'):
            row[f'observed_{var}_contrast'] = info[f'{var}_anchor_{suffix}'] - controls[var].mean()
        for var in ('o2', 'aou'):
            row[f'expected_{var}_contrast'] = (float(anchor[f'{var}_expected'].iloc[0] - controls[f'{var}_expected'].mean())
                                               if len(anchor) and len(controls) else np.nan)
        if 'analog_lat' in group and group['analog_lat'].notna().all() and len(anchor) and len(controls):
            displacement = group['analog_lat'].abs() - group['lat'].abs()
            row['anchor_poleward_displacement_deg'] = float(displacement[anchor.index].iloc[0])
            row['poleward_displacement_deg'] = float(displacement[anchor.index].iloc[0]
                                                     - displacement[controls.index].mean())
        set_rows.append(row)
    sets = pd.DataFrame(set_rows)

    summary_rows = []
    for (location, variant), frame_all in sets.groupby(['location', 'variant'], sort=True):
        # Keep the published bootstrap seed labels independent of output names.
        seed_variant = variant.replace('analog', 'analogue', 1)
        frame_all = frame_all[frame_all['expected_o2_contrast'].notna()]
        groups = [('all', frame_all)] + [(kind, part) for kind, part in frame_all.groupby('type')]
        groups += [(f'{kind} | {basin}', part) for (kind, basin), part in frame_all.groupby(['type', 'basin'])]
        groups += [(f'{kind} | {region}', part) for (kind, region), part in frame_all.groupby(['type', 'region'])]
        for label, frame in groups:
            platforms = frame['anchor_platform_number'].to_numpy()
            row = {'location': location, 'variant': variant, 'group': label, 'n_sets': len(frame),
                   'n_anchor_platforms': int(np.unique(platforms).size),
                   'observed_do_contrast_median': frame['observed_do_contrast'].median(),
                   'observed_aou_contrast_median': frame['observed_aou_contrast'].median()}
            quantities = [('expected_o2_contrast', 'expected_o2'), ('expected_aou_contrast', 'expected_aou')]
            if 'poleward_displacement_deg' in frame and frame['poleward_displacement_deg'].notna().all():
                quantities.append(('poleward_displacement_deg', 'poleward'))
            for col, prefix in quantities:
                values = frame[col].to_numpy(float)
                boot = (_platform_bootstrap(platforms, lambda idx: np.median(values[idx]), draws,
                                            _stable_analysis_seed(base_seed, 'scv_isopycnal_analogue', location,
                                                                  seed_variant, col, label))
                        if len(values) >= 3 else np.array([]))
                row.update({f'{prefix}_median': np.median(values),
                            f'{prefix}_ci_low': np.percentile(boot, 2.5) if boot.size else np.nan,
                            f'{prefix}_ci_high': np.percentile(boot, 97.5) if boot.size else np.nan,
                            f'{prefix}_fraction_positive': float((values > 0).mean())})
            for observed, expected in (('observed_do_contrast', 'expected_o2_contrast'),
                                       ('observed_aou_contrast', 'expected_aou_contrast')):
                pair = frame[[observed, expected]].dropna()
                row[f'spearman_{observed.split("_")[1]}'] = (float(spearmanr(pair[observed], pair[expected])[0])
                                                              if len(pair) > 5 else np.nan)
            summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)

    out_dir = (Path(output_dir) if output_dir is not None
               else cfg.output_dir('scv_isopycnal_analog', region_slug))
    if save_data:
        out_dir.mkdir(parents=True, exist_ok=True)
        members.to_parquet(out_dir / 'scv_isopycnal_analog_members.parquet', index=False)
        sets.to_parquet(out_dir / 'scv_isopycnal_analog_sets.parquet', index=False)
        summary.to_parquet(out_dir / 'scv_isopycnal_analog_summary.parquet', index=False)
        print(f'[*] SCV isopycnal analog saved to {out_dir}')
    return {'members': members, 'sets': sets, 'summary': summary, 'output_dir': str(out_dir)}


def calculate_scv_surface_matches(
    argo_data_dir: str | Path | None = None,
    contrast_dir: str | Path | None = None,
    woa_root: str | Path | None = None,
    output_dir: str | Path | None = None,
    save_data: bool = True,
) -> dict:
    """Locate winter surface analogs using supported core properties and lens bounds."""

    wm_cfg = _scv_watermass_config()
    sigma_tolerance = float(wm_cfg['surface_sigma_tolerance'])
    fraction = float(wm_cfg['surface_closest_fraction'])
    spice_tolerance = float(wm_cfg['surface_spice_tolerance'])
    region_slug = _current_region_key()
    cfg = DetectionConfig()

    profiles = pd.read_parquet(cfg.output_dir('argo_do_occurrence', region_slug) / 'argo_do_occurrence_profiles.parquet')
    scv = profiles.loc[profiles['scv_associated'].astype(bool)].rename(columns={'Profile_number': 'profile_number'})
    lens = _scv_anchor_lens_records(scv['profile_number'].astype(int)).set_index('anchor_profile_number')
    columns = _scv_queue_profile_columns(scv[['profile_number', 'year']], argo_data_dir, support='hydrography')
    surface = _woa23_surface_months(woa_root)
    lat, lon = surface['lat'], surface['lon']
    lat2d, lon2d = np.meshgrid(lat, lon, indexing='ij')
    domains = _woa23_basin_domains(lat, lon)
    finite = np.isfinite(surface['sigma0'])
    month = np.arange(1, 13)[:, None, None]
    late_winter = finite & np.where((lat2d > 0)[None], np.isin(month, wm_cfg['surface_months_north']),
                                    np.isin(month, wm_cfg['surface_months_south']))

    def domain_of(basin: str, lat0: float) -> np.ndarray:
        return domains[basin] & (np.sign(lat2d) == np.sign(lat0))

    def matched_cells(sigma: float, spice: float, domain: np.ndarray) -> np.ndarray:
        return ((np.abs(surface['sigma0'] - sigma) <= sigma_tolerance) & (np.abs(surface['spice'] - spice) <= spice_tolerance)
                & domain & late_winter).any(axis=0)

    counts = {f'{measure}_{kind}': np.zeros(lat2d.shape, dtype=int)
              for measure in ('density', 'closest') for kind in ('minty', 'spicy')}
    core_rows = []
    for profile in scv.itertuples():
        pn, lat0, lon0 = int(profile.profile_number), float(profile.lat), float(profile.lon)
        record = lens.loc[pn]
        col = columns[pn]
        depth = float(record['core_depth_m'])
        support = _scv_core_ts_support(col, float(record['core_pressure_db']))
        sigma = spice = np.nan
        if support['core_ts_supported']:
            sigma = float(np.interp(depth, col['depth'], col['sigma0'], left=np.nan, right=np.nan))
            spice = float(np.interp(depth, col['depth'], col['spice'], left=np.nan, right=np.nan))
        kind = {'M': 'minty', 'S': 'spicy'}[record['mccoy_scv_type']]
        basin = _residual_basin_of(lat0, lon0)
        row = {'profile_number': pn, 'platform_number': int(profile.platform_number), 'type': kind, 'basin': basin,
               'is_ke': bool(profile.is_ke), 'lon': lon0, 'lat': lat0, 'core_depth_m': depth, 'sigma0_core': sigma,
               'spice_core': spice, **support}
        if np.isfinite(sigma) and np.isfinite(spice):
            band = ((np.abs(surface['sigma0'] - sigma) <= sigma_tolerance) & domain_of(basin, lat0)
                    & late_winter)
            distance = np.abs(surface['spice'] - spice)
            cut = float(np.quantile(distance[band], fraction)) if band.any() else np.nan
            density = band.any(axis=0)
            closest = (band & (distance <= cut)).any(axis=0)
            fixed = (band & (distance <= spice_tolerance)).any(axis=0)
            counts[f'density_{kind}'] += density
            counts[f'closest_{kind}'] += closest
            row.update({'band_records': int(band.sum()), 'closest_records': int((band & (distance <= cut)).sum()),
                        'spice_distance_cut': cut,
                        'min_spice_distance': float(distance[band].min()) if band.any() else np.nan,
                        'density_cells': int(density.sum()), 'closest_cells': int(closest.sum()),
                        'fixed_cells': int(fixed.sum()), 'fixed_mean_abs_lat': _cos_weighted_abs_lat(fixed, lat2d),
                        'density_mean_abs_lat': _cos_weighted_abs_lat(density, lat2d),
                        'closest_mean_abs_lat': _cos_weighted_abs_lat(closest, lat2d)})
        core_rows.append(row)
    cores = pd.DataFrame(core_rows)
    fields = {'lon': lon, 'lat': lat, **counts,
              **{f'n_{kind}': int((cores['type'].eq(kind) & cores['sigma0_core'].notna() & cores['spice_core'].notna()).sum())
                 for kind in ('minty', 'spicy')}}

    source = (Path(contrast_dir) if contrast_dir is not None
              else cfg.output_dir('scv_core_oxygen_contrast', region_slug))
    contrast = pd.read_parquet(source / 'scv_core_oxygen_contrast_sets.parquet')
    pair_rows = []
    for item in contrast.itertuples():
        domain = domain_of(item.basin, item.lat)
        lens_cells = matched_cells(item.sigma0_core, item.spice_anchor_isopycnal, domain)
        background_cells = matched_cells(item.sigma0_core, item.spice_controls_isopycnal, domain)
        lens_lat = _cos_weighted_abs_lat(lens_cells, lat2d)
        background_lat = _cos_weighted_abs_lat(background_cells, lat2d)
        pair_rows.append({'match_set_id': item.match_set_id, 'months': 'late_winter', 'spice_tolerance': spice_tolerance,
                          'type': item.type, 'region': item.region, 'basin': item.basin,
                          'anchor_platform_number': int(item.anchor_platform_number),
                          'abs_lat_observed': abs(float(item.lat)), 'core_ts_supported': item.core_ts_supported,
                          'lens_cells': int(lens_cells.sum()) if np.isfinite(item.spice_anchor_isopycnal) else np.nan,
                          'background_cells': (int(background_cells.sum())
                                               if np.isfinite(item.spice_controls_isopycnal) else np.nan),
                          'lens_mean_abs_lat': lens_lat,
                          'lens_mean_lon': _cos_weighted_mean_lon(lens_cells, lat2d, lon2d),
                          'background_mean_abs_lat': background_lat,
                          'lens_minus_background_deg': lens_lat - background_lat})
    lens_background = pd.DataFrame(pair_rows)

    out_dir = (Path(output_dir) if output_dir is not None
               else cfg.output_dir('scv_surface_matches', region_slug))
    if save_data:
        out_dir.mkdir(parents=True, exist_ok=True)
        cores.to_parquet(out_dir / 'scv_surface_match_cores.parquet', index=False)
        np.savez_compressed(out_dir / 'scv_surface_match_fields.npz', **fields)
        lens_background.to_parquet(out_dir / 'scv_surface_match_lens_background.parquet', index=False)
        print(f'[*] SCV surface matches saved to {out_dir}')
    return {'cores': cores, 'fields': fields, 'lens_background': lens_background,
            'output_dir': str(out_dir)}
