"""Matched odds ratios, core oxygen contrasts and common-grid sensitivity."""

from pathlib import Path

import gsw
import numpy as np
import pandas as pd

from oxygen.argo.argo_io import load_argo_data
from oxygen.argo.cases import _profile_value_on_isopycnal
from oxygen.argo.scv.identity import _scv_anchor_lens_records
from oxygen.argo.scv.matched_control import (
    _bootstrap_matched_or_by_cluster,
    _matched_dependency_components,
    _matched_set_cells,
    _scv_matched_scope_mask,
)
from oxygen.core.config import _PROC_CFG, _PATHS_CFG, _scv_matched_control_config
from oxygen.core.detection import (
    _format_detection_value,
    _prepare_do_profile_for_detection,
    calculate_delta_do,
    DetectionConfig,
)
from oxygen.core.region import _current_region_key, _residual_basin_of
from oxygen.core.stats import _mantel_haenszel_from_strata, _platform_bootstrap, _stable_analysis_seed


def _scv_matched_effects_path(region_slug: str | None = None) -> Path:
    return _scv_matched_queue_path(region_slug).with_name('scv_matched_effects.parquet')


def _scv_matched_queue_display(queue: pd.DataFrame) -> pd.DataFrame:
    return queue.assign(
        role=np.where(queue['is_scv'], 'anchor', 'control'),
        type=queue['anchor_scv_type'].map({'M': 'minty', 'S': 'spicy'}),
        region=np.where(queue['anchor_is_ke'], 'KE box', 'Outside KE'),
    )


def _scv_core_ts_support(column: dict, target_db: float) -> dict:
    """Test the measured T/S bracket using the gap limit at the requested pressure."""
    limits = _PROC_CFG['processing']['scv_core_ts_support']
    key = 'upper_gap_dbar' if target_db <= limits['split_dbar'] else 'deep_gap_dbar'
    limit = float(limits[key])
    p = column['measured_ts_pressure_db']
    lo = p[p <= target_db]
    hi = p[p >= target_db]
    upper = float(lo.max()) if lo.size else np.nan
    lower = float(hi.min()) if hi.size else np.nan
    gap = lower - upper
    return {'core_pressure_db': target_db, 'ts_upper_pressure_db': upper, 'ts_lower_pressure_db': lower,
            'ts_gap_db': gap, 'ts_gap_limit_db': limit, 'core_ts_supported': gap <= limit}


def _scv_queue_profile_columns(
    queue: pd.DataFrame, argo_data_dir: str | Path | None = None, *, support: str = 'joint',
) -> dict[int, dict]:
    """Use separate QC and depth support for oxygen, hydrography and joint comparisons."""
    if support not in {'joint', 'oxygen', 'hydrography'}:
        raise ValueError(f'Unknown profile support: {support}')
    cfg = DetectionConfig()
    raw = pd.concat(
        [load_argo_data(int(year), argo_data_dir, profile_ids=set(ids.astype(int)))
         for year, ids in queue.groupby('year')['profile_number']],
        ignore_index=True,
    )
    columns = {}
    for profile_number, profile in raw.groupby('Profile_number', sort=False):
        if support == 'hydrography':
            cleaned = profile.dropna(subset=['Depth', 'Temperature', 'Salinity'])
            for flag in ('Temperature_Flag', 'Salinity_Flag'):
                if flag in cleaned:
                    cleaned = cleaned.loc[cleaned[flag].isin([1, 2, 5, 8, '1', '2', '5', '8'])]
            cleaned = cleaned.sort_values('Depth', kind='stable').drop_duplicates('Depth')
        else:
            cleaned, _ = _prepare_do_profile_for_detection(profile, cfg, oxygen_only=support == 'oxygen')
            if cleaned is None:
                raise ValueError(f'Queue profile {profile_number} fails the shared DO preprocessing.')
            if support == 'oxygen':
                columns[int(profile_number)] = {'depth': cleaned['Depth'].to_numpy(float),
                                                'do': cleaned['DO'].to_numpy(float)}
                continue
        lon, lat = float(profile['Longitude'].iloc[0]), float(profile['Latitude'].iloc[0])
        depth = cleaned['Depth'].to_numpy(float)
        pressure = gsw.p_from_z(-depth, lat)
        temperature = cleaned['Temperature'].to_numpy(float)
        salinity = cleaned['Salinity'].to_numpy(float)
        absolute_salinity = gsw.SA_from_SP(salinity, pressure, lon, lat)
        conservative = gsw.CT_from_t(absolute_salinity, temperature, pressure)
        # Use observed T/S levels only, independent of oxygen availability.
        measured = profile.dropna(subset=['Depth', 'Temperature', 'Salinity'])
        measured = measured.loc[measured['Temperature_Flag'].isin([1, 2, '1', '2'])
                                & measured['Salinity_Flag'].isin([1, 2, '1', '2'])]
        column = {'depth': depth, 'sigma0': gsw.sigma0(absolute_salinity, conservative),
                  'spice': gsw.spiciness0(absolute_salinity, conservative),
                  'measured_ts_pressure_db': gsw.p_from_z(-measured['Depth'].to_numpy(float), lat)}
        if support == 'joint':
            theta = gsw.pt0_from_t(absolute_salinity, temperature, pressure)
            oxygen = cleaned['DO'].to_numpy(float)
            o2sat = gsw.O2sol_SP_pt(salinity, theta)
            column.update(do=oxygen, salinity=salinity, theta=theta, o2sat=o2sat, aou=o2sat - oxygen)
        columns[int(profile_number)] = column
    return columns


def _restore_bootstrap_input_order(queue: pd.DataFrame) -> pd.DataFrame:
    """Preserve the greedy allocation order when replaying a saved cohort."""

    order = queue['bootstrap_input_order']
    if order.isna().any() or order.duplicated().any():
        raise ValueError('Bootstrap order must identify each matched participant once.')
    return queue.sort_values('bootstrap_input_order')


def _summarize_scv_matched_queue(
    queue: pd.DataFrame,
    label: str,
    *,
    scopes: tuple[str, ...] = ('Global', 'Global excluding KE'),
    thresholds: tuple[float, ...] = (20.0, 35.0, 50.0),
    outcome: str = 'profile',
    outcome_prefix: str | None = None,
    seed_outcome: str | None = None,
) -> pd.DataFrame:
    """Estimate Mantel–Haenszel odds ratios with float and dependency-cluster intervals."""

    match_cfg = _scv_matched_control_config()
    iterations = int(match_cfg['bootstrap_iterations'])
    base_seed = int(match_cfg['random_seed'])
    outcome_prefix = outcome_prefix or 'has_delta_do_'
    seed_outcome = outcome if seed_outcome is None else seed_outcome
    queue = _restore_bootstrap_input_order(queue)
    rows = []
    for scope in scopes:
        anchors = queue.loc[queue['is_scv'].astype(bool)].drop_duplicates('match_set_id')
        scope_ids = set(anchors.loc[_scv_matched_scope_mask(anchors, scope), 'match_set_id'].astype(str))
        scoped = queue.loc[queue['match_set_id'].astype(str).isin(scope_ids)].copy()
        dependency = _matched_dependency_components(scoped)
        for threshold in thresholds:
            cells = _matched_set_cells(scoped, f'{outcome_prefix}{_format_detection_value(float(threshold))}')
            if not cells.empty:
                cells = cells.merge(dependency, on='match_set_id', how='left', validate='one_to_one')
                cells['anchor_platform'] = cells['anchor_platform_number']
            scv_n = int(len(cells))
            control_n = int(cells[['c', 'd']].sum(axis=1).sum()) if not cells.empty else 0
            scv_k = int(cells['a'].sum()) if not cells.empty else 0
            control_k = int(cells['c'].sum()) if not cells.empty else 0
            result = {
                'queue': label, 'outcome': outcome, 'scope': scope, 'threshold_umol_kg': float(threshold),
                'n_matched_sets': scv_n, 'n_anchor_profiles': scv_n,
                'n_control_profiles': control_n, 'scv_numerator': scv_k,
                'control_numerator': control_k,
                'scv_rate': float(scv_k / scv_n) if scv_n else np.nan,
                'control_rate': float(control_k / control_n) if control_n else np.nan,
                'matched_mantel_haenszel_or': _mantel_haenszel_from_strata(
                    *cells[['a', 'b', 'c', 'd']].to_numpy(float).T) if scv_n else np.nan,
            }
            for cluster in ('anchor_platform', 'dependency_component'):
                low, high, valid, zero, infinite = _bootstrap_matched_or_by_cluster(
                    cells, cluster_col=cluster, iterations=iterations,
                    random_seed=_stable_analysis_seed(
                        base_seed, label, scope, float(threshold), seed_outcome, cluster
                    ),
                )
                result.update({
                    f'{cluster}_bootstrap_requested': iterations,
                    f'{cluster}_bootstrap_valid': int(valid),
                    f'{cluster}_bootstrap_undefined_draws': int(iterations - valid),
                    f'{cluster}_bootstrap_zero_draws': int(zero),
                    f'{cluster}_bootstrap_infinite_draws': int(infinite),
                    f'{cluster}_bootstrap_ci_low_raw': low,
                    f'{cluster}_bootstrap_ci_high_raw': high,
                })
            rows.append(result)
    return pd.DataFrame(rows)


def _scv_matched_queue_path(region_slug: str | None = None) -> Path:
    return (
        DetectionConfig().output_dir('scv_matched_effects', region_slug or _current_region_key())
        / 'qualified_analysis_queue.parquet'
    )


def calculate_scv_core_oxygen_contrast(
    queue_path: str | Path | None = None,
    argo_data_dir: str | Path | None = None,
    peak_threshold: float = 20.0,
    output_dir: str | Path | None = None,
    save_data: bool = True,
) -> dict:
    """Compare each anchor to its matched controls on the core isopycnal and at fixed depth."""

    match_cfg = _scv_matched_control_config()
    draws = int(match_cfg['bootstrap_iterations'])
    base_seed = int(match_cfg['random_seed'])
    region_slug = _current_region_key()
    queue = _scv_matched_queue_display(
        pd.read_parquet(Path(queue_path) if queue_path is not None else _scv_matched_queue_path(region_slug))
    )
    cfg = DetectionConfig()
    columns = _scv_queue_profile_columns(queue, argo_data_dir)
    oxygen = _scv_queue_profile_columns(queue, argo_data_dir, support='oxygen')
    lens = _scv_anchor_lens_records(
        queue.loc[queue['is_scv'].astype(bool), 'profile_number'].astype(int)
    ).set_index('anchor_profile_number')
    tag = _format_detection_value(float(peak_threshold))
    isopycnal_vars = ('do', 'theta', 'o2sat', 'aou', 'spice')

    def at_depth(profile_number: int, var: str, depth: float, *, oxygen_only: bool = False) -> float:
        col = (oxygen if oxygen_only else columns)[profile_number]
        return float(np.interp(depth, col['depth'], col[var], left=np.nan, right=np.nan))

    def on_isopycnal(profile_number: int, var: str, sigma: float) -> float:
        col = columns[profile_number]
        return _profile_value_on_isopycnal(col['sigma0'], col[var], sigma)

    def control_mean(values: list[float]) -> float:
        values = np.asarray(values, dtype=float)
        return np.nanmean(values) if np.isfinite(values).any() else np.nan

    rows, member_rows = [], []
    for set_id, group in queue.groupby('match_set_id', sort=True):
        anchor = group.loc[group['is_scv'].astype(bool)].iloc[0]
        control_rows = group.loc[~group['is_scv'].astype(bool)]
        controls = control_rows['profile_number'].astype(int).tolist()
        anchor_pn, core = int(anchor['profile_number']), float(anchor['anchor_core_depth_m'])
        record = lens.loc[anchor_pn]
        support = _scv_core_ts_support(columns[anchor_pn], float(record['core_pressure_db']))
        sigma_core = at_depth(anchor_pn, 'sigma0', core) if support['core_ts_supported'] else np.nan
        row = {'match_set_id': set_id, 'anchor_profile_number': anchor_pn,
               'anchor_platform_number': int(anchor['platform_number']), 'type': anchor['type'],
               'region': anchor['region'], 'core_depth_m': core, 'sigma0_core': sigma_core,
               'n_controls': len(controls), **support}
        core_valid = np.isfinite(sigma_core)
        for var in isopycnal_vars:
            anchor_value = at_depth(anchor_pn, var, core) if core_valid else np.nan
            row[f'{var}_anchor_isopycnal'] = anchor_value
            comparisons = [on_isopycnal(pn, var, sigma_core) for pn in controls]
            if var == 'do':
                row['n_controls_on_isopycnal'] = int(np.isfinite(comparisons).sum()) if core_valid else np.nan
            row[f'{var}_controls_isopycnal'] = control_mean(comparisons)
            row[f'{var}_contrast_isopycnal'] = anchor_value - row[f'{var}_controls_isopycnal']
        for var in ('do', 'theta'):
            only_do = var == 'do'
            anchor_value = at_depth(anchor_pn, var, core, oxygen_only=only_do) if only_do or core_valid else np.nan
            row[f'{var}_anchor_depth'] = anchor_value
            row[f'{var}_controls_depth'] = control_mean([
                at_depth(pn, var, core, oxygen_only=only_do) for pn in controls])
            row[f'{var}_contrast_depth'] = anchor_value - row[f'{var}_controls_depth']
        lon, lat = float(anchor['lon']), float(anchor['lat'])
        row.update({'lon': lon, 'lat': lat, 'basin': _residual_basin_of(lat, lon),
                    'lens_top_depth_m': float(record['lens_top_depth_m']),
                    'lens_bottom_depth_m': float(record['lens_bottom_depth_m'])})
        targets = [('core', core, sigma_core)]
        if bool(anchor[f'has_delta_do_{tag}']):
            peak = float(anchor[f'delta_do_peak_depth_m_{tag}'])
            sigma_peak = at_depth(anchor_pn, 'sigma0', peak)
            row.update({'peak_depth_m': peak, 'sigma0_peak': sigma_peak,
                        'peak_position': ('within' if record['lens_top_depth_m'] <= peak <= record['lens_bottom_depth_m']
                                          else 'above' if peak < record['lens_top_depth_m'] else 'below'),
                        'n_controls_on_peak_isopycnal': int(np.isfinite(
                            [on_isopycnal(pn, 'do', sigma_peak) for pn in controls]).sum())})
            for var in isopycnal_vars:
                anchor_value = at_depth(anchor_pn, var, peak)
                row[f'{var}_anchor_peak'] = anchor_value
                row[f'{var}_controls_peak'] = control_mean([on_isopycnal(pn, var, sigma_peak) for pn in controls])
                row[f'{var}_contrast_peak'] = anchor_value - row[f'{var}_controls_peak']
            targets.append(('peak', peak, sigma_peak))
        participants = [('anchor', anchor)] + [('control', control) for _, control in control_rows.iterrows()]
        for location, depth, sigma in targets:
            for role, member in participants:
                pn = int(member['profile_number'])
                if not np.isfinite(sigma):
                    values = dict.fromkeys(isopycnal_vars, np.nan)
                elif role == 'anchor':
                    values = {var: at_depth(pn, var, depth) for var in isopycnal_vars}
                else:
                    values = {var: on_isopycnal(pn, var, sigma) for var in isopycnal_vars}
                member_rows.append({
                    'match_set_id': set_id, 'location': location, 'role': role, 'profile_number': pn,
                    'platform_number': int(member['platform_number']), 'lon': float(member['lon']),
                    'lat': float(member['lat']), 'target_sigma0': sigma,
                    **values,
                })
        rows.append(row)
    sets = pd.DataFrame(rows)
    members = pd.DataFrame(member_rows)

    groups = [('all', np.ones(len(sets), dtype=bool))]
    groups += [(kind, (sets['type'] == kind).to_numpy()) for kind in ('minty', 'spicy')]
    groups += [(f'{kind} | {region}', ((sets['type'] == kind) & (sets['region'] == region)).to_numpy())
               for kind in ('minty', 'spicy') for region in ('KE box', 'Outside KE')]
    summary_rows = []
    for col in ('do_contrast_isopycnal', 'do_contrast_depth', 'theta_contrast_isopycnal', 'theta_contrast_depth',
                'o2sat_contrast_isopycnal', 'aou_contrast_isopycnal', 'spice_contrast_isopycnal'):
        for label, mask in groups:
            frame = sets.loc[mask & sets[col].notna().to_numpy()]
            values = frame[col].to_numpy(float)
            boot = _platform_bootstrap(frame['anchor_platform_number'], lambda idx: np.median(values[idx]), draws,
                                       _stable_analysis_seed(base_seed, 'scv_core_oxygen_contrast', col, label))
            summary_rows.append({
                'quantity': col, 'group': label, 'n_sets': len(frame),
                'n_anchor_platforms': frame['anchor_platform_number'].nunique(), 'median': frame[col].median(),
                'ci_low': np.percentile(boot, 2.5), 'ci_high': np.percentile(boot, 97.5),
                'fraction_positive': (frame[col] > 0).mean(),
            })
        for label, mask in (('minty − spicy', np.ones(len(sets), dtype=bool)),
                            ('minty − spicy | Outside KE', (sets['region'] == 'Outside KE').to_numpy())):
            frame = sets.loc[mask & sets[col].notna().to_numpy()]
            values, minty = frame[col].to_numpy(float), frame['type'].eq('minty').to_numpy()

            def difference(idx: np.ndarray) -> float:
                kinds = minty[idx]
                return (np.median(values[idx][kinds]) - np.median(values[idx][~kinds])
                        if kinds.any() and (~kinds).any() else np.nan)

            boot = _platform_bootstrap(frame['anchor_platform_number'], difference, draws,
                                       _stable_analysis_seed(base_seed, 'scv_core_oxygen_contrast', col, label))
            summary_rows.append({
                'quantity': col, 'group': label, 'n_sets': len(frame),
                'n_anchor_platforms': frame['anchor_platform_number'].nunique(),
                'median': difference(np.arange(len(frame))),
                'ci_low': np.percentile(boot, 2.5), 'ci_high': np.percentile(boot, 97.5),
                'fraction_positive': np.nan,
            })
    summary = pd.DataFrame(summary_rows)

    peaks = sets.loc[sets['peak_position'].notna()]
    peak_rows = []
    for kind in ('minty', 'spicy'):
        for position, mask in (('all', np.ones(len(peaks), dtype=bool)),
                               ('within', peaks['peak_position'].eq('within').to_numpy()),
                               ('outside', peaks['peak_position'].ne('within').to_numpy())):
            frame = peaks.loc[mask & peaks['type'].eq(kind).to_numpy()]
            peak_rows.append({
                'type': kind, 'peak_position': position, 'n_anchors': len(frame),
                'n_anchor_platforms': frame['anchor_platform_number'].nunique(),
                **{f'median_{var}_contrast_{location}': frame[f'{var}_contrast_{suffix}'].median()
                   for var in ('do', 'aou', 'spice') for location, suffix in (('core', 'isopycnal'), ('peak', 'peak'))},
                'n_peak_do_contrast_positive': int((frame['do_contrast_peak'] > 0).sum()),
                'n_peak_aou_contrast_negative': int((frame['aou_contrast_peak'] < 0).sum()),
                'n_peak_spice_contrast_negative': int((frame['spice_contrast_peak'] < 0).sum()),
                'n_peak_spice_contrast_below_core': int(
                    (frame['spice_contrast_peak'] < frame['spice_contrast_isopycnal']).sum()),
                'median_peak_minus_core_sigma0': (frame['sigma0_peak'] - frame['sigma0_core']).median(),
                'median_peak_minus_core_depth_m': (frame['peak_depth_m'] - frame['core_depth_m']).median(),
            })
    peak_summary = pd.DataFrame(peak_rows)

    out_dir = (Path(output_dir) if output_dir is not None
               else cfg.output_dir('scv_core_oxygen_contrast', region_slug))
    if save_data:
        out_dir.mkdir(parents=True, exist_ok=True)
        sets.to_parquet(out_dir / 'scv_core_oxygen_contrast_sets.parquet', index=False)
        members.to_parquet(out_dir / 'scv_core_oxygen_contrast_members.parquet', index=False)
        summary.to_parquet(out_dir / 'scv_core_oxygen_contrast_summary.parquet', index=False)
        peak_summary.to_parquet(out_dir / 'scv_core_oxygen_contrast_peak_summary.parquet', index=False)
        print(f'[*] SCV core oxygen contrast saved to {out_dir}')
    return {'sets': sets, 'members': members, 'summary': summary, 'peak_summary': peak_summary,
            'output_dir': str(out_dir)}


def _common_vertical_grid_cells() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    grid = pd.read_csv(_PATHS_CFG['paths']['common_vertical_grid'], float_precision='round_trip')
    return (grid['level_depth_m'].to_numpy(float), grid['cell_top_m'].to_numpy(float),
            grid['cell_bottom_m'].to_numpy(float))


def _degrade_profile_to_levels(
    cleaned: pd.DataFrame,
    levels: np.ndarray,
    cell_top: np.ndarray,
    cell_bottom: np.ndarray,
    operator: str,
) -> pd.DataFrame:
    """Apply one common vertical sampling operator to a cleaned cast."""
    z = cleaned['Depth'].to_numpy(float)
    present = (levels >= z[0]) & (levels <= z[-1])
    out = {'Depth': levels[present]}
    top = np.maximum(cell_top[present], z[0])
    bottom = np.minimum(cell_bottom[present], z[-1])
    for var in ('DO', 'Temperature', 'Salinity'):
        values = cleaned[var].to_numpy(float)
        if operator == 'point':
            out[var] = np.interp(levels[present], z, values)
            continue
        cumulative = np.r_[0.0, np.cumsum(np.diff(z) * (values[1:] + values[:-1]) / 2.0)]

        def integral(depth):
            j = np.clip(np.searchsorted(z, depth, side='right') - 1, 0, len(z) - 2)
            return cumulative[j] + (depth - z[j]) * (values[j] + np.interp(depth, z, values)) / 2.0

        out[var] = (integral(bottom) - integral(top)) / (bottom - top)
    return pd.DataFrame(out)


def calculate_scv_matched_level_sensitivity(
    queue_path: str | Path | None = None,
    argo_data_dir: str | Path | None = None,
    thresholds: tuple[float, ...] = (20.0, 35.0, 50.0),
    operators: tuple[str, ...] = ('point', 'cell'),
    output_dir: str | Path | None = None,
    save_data: bool = True,
) -> dict:
    """Redetect peaks on a common grid without changing the matched sets."""

    region_slug = _current_region_key()
    queue = pd.read_parquet(Path(queue_path) if queue_path is not None else _scv_matched_queue_path(region_slug))
    cfg = DetectionConfig(do_threshold=0.0, anomaly_min_depth=300.0)
    levels, cell_top, cell_bottom = _common_vertical_grid_cells()
    grid = pd.DataFrame({'level_depth_m': levels, 'cell_top_m': cell_top, 'cell_bottom_m': cell_bottom})
    raw = pd.concat(
        [load_argo_data(int(year), argo_data_dir, profile_ids=set(ids.astype(int)))
         for year, ids in queue.groupby('year')['profile_number']],
        ignore_index=True,
    )
    raw['Profile_number'] = raw['Profile_number'].astype(int)

    def best_peaks(frame: pd.DataFrame) -> pd.DataFrame:
        detected = calculate_delta_do(frame, detection_config=cfg)
        if detected.empty:
            return pd.DataFrame(columns=['Profile_number', 'delta_do', 'depth'])
        return detected.drop_duplicates('Profile_number')[['Profile_number', 'delta_do', 'depth']]

    info, degraded = [], {operator: [] for operator in operators}
    for profile_number, profile in raw.groupby('Profile_number', sort=True):
        cleaned, _ = _prepare_do_profile_for_detection(profile, cfg)
        if cleaned is None:
            raise ValueError(f'Queue profile {profile_number} fails the shared DO preprocessing.')
        z = cleaned['Depth'].to_numpy(float)
        row = {'Profile_number': int(profile_number),
               'clean_levels_300_1000': int(((z >= 300.0) & (z <= 1000.0)).sum())}
        for operator in operators:
            frame = _degrade_profile_to_levels(cleaned, levels, cell_top, cell_bottom, operator)
            frame['Profile_number'] = int(profile_number)
            degraded[operator].append(frame)
            row[f'{operator}_levels_300_1000'] = int(((frame['Depth'] >= 300) & (frame['Depth'] <= 1000)).sum())
        info.append(row)
    profiles = pd.DataFrame(info)
    peaks = {'orig': best_peaks(raw)}
    peaks.update({operator: best_peaks(pd.concat(parts, ignore_index=True)) for operator, parts in degraded.items()})
    for label, best in peaks.items():
        best = best.rename(columns={'delta_do': f'{label}_delta_do', 'depth': f'{label}_peak_depth_m'})
        best['Profile_number'] = best['Profile_number'].astype(int)
        profiles = profiles.merge(best, on='Profile_number', how='left', validate='one_to_one')

    matched = queue.merge(profiles, left_on='profile_number', right_on='Profile_number', how='left', validate='one_to_one')
    for label in peaks:
        for threshold in thresholds:
            tag = _format_detection_value(float(threshold))
            matched[f'{label}_has_delta_do_{tag}'] = matched[f'{label}_delta_do'].fillna(-np.inf) >= float(threshold)
    effects = pd.concat([
        _summarize_scv_matched_queue(
            matched, 'primary_metadata_supported', thresholds=tuple(thresholds), outcome=label,
            outcome_prefix=f'{label}_has_delta_do_', seed_outcome='profile',
        )
        for label in peaks
    ], ignore_index=True)

    out_dir = (Path(output_dir) if output_dir is not None
               else DetectionConfig().output_dir('scv_matched_level_sensitivity', region_slug))
    if save_data:
        out_dir.mkdir(parents=True, exist_ok=True)
        profiles.to_parquet(out_dir / 'scv_matched_level_sensitivity_profiles.parquet', index=False)
        effects.to_parquet(out_dir / 'scv_matched_level_sensitivity_effects.parquet', index=False)
        grid.to_parquet(out_dir / 'scv_matched_level_sensitivity_grid.parquet', index=False)
        print(f'[*] SCV matched level sensitivity saved to {out_dir}')
    return {'profiles': profiles, 'effects': effects, 'grid': grid, 'output_dir': str(out_dir)}


def _scv_matching_summary(queue: pd.DataFrame) -> pd.DataFrame:
    anchors = queue[queue['is_scv']]
    controls = queue[~queue['is_scv']]
    first = queue.iloc[0]
    specs = [
        ('Distance (km)', f"≤ {first['spatial_caliper_km']:g} km", controls['match_distance_km']),
        ('Absolute year difference', f"≤ {first['year_caliper']:g} years", controls['match_year_delta']),
        ('Cyclic month difference', f"≤ {first['month_caliper']:g} months", controls['match_month_delta']),
        ('Absolute ln(1 + EKE) difference', 'Same EKE decile; score, no fixed caliper', controls['match_log_eke_delta']),
        ('Deepest jointly valid depth difference (m)', f"≤ {first['max_depth_caliper_m']:g} m",
         controls['match_max_depth_delta_m']),
        ('Valid levels: anchors', '300–1,000 m', anchors['n_clean_common_levels_300_1000']),
        ('Valid levels: controls', '300–1,000 m', controls['n_clean_common_levels_300_1000']),
    ]
    rows = []
    for variable, condition, values in specs:
        values = pd.to_numeric(values, errors='coerce').dropna()
        quantiles = values.quantile([0.25, 0.5, 0.75])
        row = {'variable': variable, 'condition': condition, 'n': len(values),
               'median': quantiles.loc[0.5], 'q25': quantiles.loc[0.25], 'q75': quantiles.loc[0.75]}
        if variable in ('Absolute year difference', 'Cyclic month difference'):
            row.update({f'difference_{k}_pct': 100 * values.eq(k).mean() for k in (0, 1, 2)})
        rows.append(row)
    return pd.DataFrame(rows)
