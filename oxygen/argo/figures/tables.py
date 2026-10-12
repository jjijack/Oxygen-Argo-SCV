"""Create the supplementary tables and positive-anchor dataset."""

from pathlib import Path

import numpy as np
import pandas as pd

from oxygen.argo.figures.journal import _journal_write_sources, _unicode_signed
from oxygen.argo.local_eke import _argo_local_eke_config
from oxygen.argo.polarity import _argo_do_polarity_config
from oxygen.argo.scv.effects import (
    _scv_matched_effects_path,
    _scv_matched_queue_display,
    _scv_matched_queue_path,
    _scv_matching_summary,
)
from oxygen.argo.scv.identity import _scv_anchor_lens_records
from oxygen.argo.scv.watermass import _scv_watermass_config
from oxygen.core.config import circle_enlargement_factor
from oxygen.core.detection import _format_detection_value, DetectionConfig
from oxygen.core.region import _current_region_key, _region_lon_mask


def _format_or_interval(low: float, high: float) -> str:
    if np.isnan(low) or np.isnan(high) or (low == high and (low == 0 or np.isinf(low))):
        return 'NE'

    def one(value: float) -> str:
        if not np.isfinite(value):
            return '∞'
        return '0' if value == 0 else f'{value:.2f}'
    return f'{one(low)}–{one(high)}'


def _matched_effect_rows(effects: pd.DataFrame, label_col: str, label: str) -> list[dict]:
    rows = []
    for _, r in effects.sort_values('threshold_umol_kg').iterrows():
        row = {
            label_col: label, 'threshold': int(r['threshold_umol_kg']),
            'anchors': f"{int(r['scv_numerator'])}/{int(r['n_matched_sets'])} ({100 * r['scv_rate']:.1f})",
            'controls': f"{int(r['control_numerator'])}/{int(r['n_control_profiles'])} ({100 * r['control_rate']:.1f})",
            'matched_or': r['matched_mantel_haenszel_or'],
            'anchor_float_ci': _format_or_interval(r['anchor_platform_bootstrap_ci_low_raw'],
                                                   r['anchor_platform_bootstrap_ci_high_raw']),
            'dependency_component_ci': _format_or_interval(r['dependency_component_bootstrap_ci_low_raw'],
                                                           r['dependency_component_bootstrap_ci_high_raw']),
            'anchor_float_valid_draws': int(r['anchor_platform_bootstrap_valid']),
            'dependency_component_valid_draws': int(r['dependency_component_bootstrap_valid']),
            'requested_draws': int(r['anchor_platform_bootstrap_requested']),
        }
        rows.append(row)
    return rows


def _matched_effect_markdown(frame: pd.DataFrame, label_col: str, label_header: str) -> str:
    header = [label_header, 'ΔDO threshold (μmol kg⁻¹)', 'Anchors positive/total (%)', 'Controls positive/total (%)',
              'Matched OR', 'Anchor-float 95% interval', 'Dependency-component 95% interval']
    columns = [label_col, 'threshold', 'anchors', 'controls', 'matched_or', 'anchor_float_ci', 'dependency_component_ci']
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join(['---'] * len(header)) + '|']
    last = None
    for _, r in frame.iterrows():
        cells = []
        for column in columns:
            value = r[column]
            if column == label_col:
                if value == last:
                    value = ''
                else:
                    last = value
            elif column == 'matched_or':
                if np.isfinite(value):
                    value = f'{value:.2f}' if value < 10 else f'{value:.1f}'
                else:
                    value = '∞'
            elif column.endswith('_ci'):
                valid = r[column.removesuffix('_ci') + '_valid_draws']
                if valid < r['requested_draws']:
                    value = f'{value} (n={valid})'
            cells.append(str(value))
        lines.append('| ' + ' | '.join(cells) + ' |')
    if frame[['anchor_float_ci', 'dependency_component_ci']].eq('NE').any(axis=None):
        lines += ['', 'NE means both interval endpoints are zero or both are infinite.']
    return '\n'.join(lines)


def _core_oxygen_contrast_table(summary: pd.DataFrame) -> pd.DataFrame:
    labels = {
        'all': 'All anchors', 'minty': 'Minty', 'minty | KE box': 'Minty, KE', 'minty | Outside KE': 'Minty, outside KE',
        'spicy': 'Spicy', 'spicy | KE box': 'Spicy, KE', 'spicy | Outside KE': 'Spicy, outside KE',
        'minty − spicy': 'Minty − spicy', 'minty − spicy | Outside KE': 'Minty − spicy, outside KE',
    }

    def interval(row: pd.Series, digits: int) -> str:
        text = f"{row['median']:.{digits}f} ({row['ci_low']:.{digits}f} to {row['ci_high']:.{digits}f})"
        return text.replace('-', '−')

    oxygen = summary[summary['quantity'] == 'do_contrast_isopycnal'].set_index('group')
    theta = summary[summary['quantity'] == 'theta_contrast_isopycnal'].set_index('group')
    return pd.DataFrame([{
        'group': label,
        'sets': f"{int(oxygen.loc[group, 'n_sets'])} ({int(oxygen.loc[group, 'n_anchor_platforms'])})",
        'oxygen_contrast_umol_kg': interval(oxygen.loc[group], 1),
        'anchors_above_controls_pct': ('' if pd.isna(oxygen.loc[group, 'fraction_positive'])
                                       else f"{100 * oxygen.loc[group, 'fraction_positive']:.0f}"),
        'potential_temperature_contrast_degc': interval(theta.loc[group], 2),
    } for group, label in labels.items()])


def _positive_anchor_lens_table(queue: pd.DataFrame, sets: pd.DataFrame, threshold: float,
                                window_m: float) -> pd.DataFrame:
    tag = _format_detection_value(float(threshold))
    peak = f'delta_do_peak_depth_m_{tag}'
    anchors = queue[queue['is_scv'].astype(bool) & queue[f'has_delta_do_{tag}'].astype(bool)]
    lens = _scv_anchor_lens_records(anchors['profile_number'].astype(int)).set_index('anchor_profile_number')
    controls = queue[~queue['is_scv'].astype(bool) & queue[f'has_delta_do_{tag}'].astype(bool)]
    contrast = sets.set_index('match_set_id')
    rows = []
    for _, anchor in anchors.iterrows():
        record = lens.loc[int(anchor['profile_number'])]
        depth = float(anchor[peak])
        nearby = controls.loc[controls['match_set_id'].eq(anchor['match_set_id']), peak].sub(depth).abs() <= window_m
        water = contrast.loc[anchor['match_set_id']]
        rows.append({
            'float': int(anchor['platform_number']), 'date': f"{pd.Timestamp(anchor['date']):%Y-%m-%d}",
            'lat': float(anchor['lat']), 'lon': float(anchor['lon']),
            'region': 'KE' if anchor['region'] == 'KE box' else 'Outside KE', 'type': anchor['type'],
            'lens_top_m': float(record['lens_top_depth_m']),
            'lens_bottom_m': float(record['lens_bottom_depth_m']),
            'core_m': float(anchor['anchor_core_depth_m']), 'core_sigma0': float(water['sigma0_core']),
            'maximum_m': depth, 'delta_do_umol_kg': float(anchor[f'delta_do_value_{tag}']),
            'maximum_in_lens': bool(record['lens_top_depth_m'] <= depth <= record['lens_bottom_depth_m']),
            'core_oxygen_contrast_umol_kg': float(water['do_contrast_isopycnal']),
            'peak_oxygen_contrast_umol_kg': float(water['do_contrast_peak']),
            'peak_aou_contrast_umol_kg': float(water['aou_contrast_peak']),
            'peak_spiciness_contrast_kg_m3': float(water['spice_contrast_peak']),
            f'control_maximum_within_{window_m:g}_m': bool(nearby.any()),
        })
    return (pd.DataFrame(rows).sort_values(['type', 'region', 'date'], ascending=[True, True, True])
            .reset_index(drop=True))


def export_scv_matched_effect_tables(
    matched_queue: str = 'primary_metadata_supported',
    level_operator: str = 'cell',
    peak_window_m: float = 100.0,
    output_dir: str | Path | None = None,
    save_data: bool = True,
) -> dict:
    """Write the supplementary tables, anchor records and supporting statistics."""

    region_slug = _current_region_key()
    cfg = DetectionConfig()
    effects = pd.read_parquet(_scv_matched_effects_path(region_slug))
    effects = effects[effects['queue'].eq(matched_queue)]
    robustness_dir = cfg.output_dir('argo_peak_robustness', region_slug)
    peak_rules = _peak_rule_table(pd.read_parquet(robustness_dir / 'argo_peak_robustness_summary.parquet'),
                                  pd.read_parquet(robustness_dir / 'argo_peak_robustness_matched.parquet'))
    peak_rule_counts = {
        'profiles': pd.read_parquet(robustness_dir / 'argo_peak_robustness_summary.parquet')['profiles'].iloc[0],
        **pd.read_parquet(robustness_dir / 'argo_peak_robustness_matched.parquet')[
            ['n_matched_sets', 'n_control_profiles']].iloc[0].to_dict(),
    }
    density_reference = _density_reference_table(pd.read_parquet(robustness_dir / 'argo_peak_robustness_density.parquet'))
    level_dir = cfg.output_dir('scv_matched_level_sensitivity', region_slug)
    levels = pd.read_parquet(level_dir / 'scv_matched_level_sensitivity_effects.parquet')
    common_levels = pd.read_parquet(level_dir / 'scv_matched_level_sensitivity_grid.parquet')['level_depth_m'].to_numpy(float)
    contrast_dir = cfg.output_dir('scv_core_oxygen_contrast', region_slug)
    contrast_summary = pd.read_parquet(contrast_dir / 'scv_core_oxygen_contrast_summary.parquet')
    contrast_full = _core_oxygen_contrast_table(contrast_summary)
    contrast = contrast_full.drop(columns='potential_temperature_contrast_degc')
    decomposition = _core_oxygen_decomposition_table(contrast_summary)
    queue = _scv_matched_queue_display(pd.read_parquet(_scv_matched_queue_path(region_slug)))
    sets = pd.read_parquet(contrast_dir / 'scv_core_oxygen_contrast_sets.parquet')
    positive = _positive_anchor_lens_table(queue, sets, 20.0, float(peak_window_m))
    positive_table = _positive_anchor_display_table(positive)
    core_records = sets.merge(
        queue.loc[queue['role'].eq('anchor'), ['match_set_id', 'has_delta_do_20']],
        on='match_set_id', validate='one_to_one',
    )
    core_records['core_in_search_layer'] = core_records['core_depth_m'].between(
        cfg.anomaly_min_depth, cfg.anomaly_max_depth)
    wm_cfg = _scv_watermass_config()
    lens_background = pd.read_parquet(cfg.output_dir('scv_surface_matches', region_slug)
                                      / 'scv_surface_match_lens_background.parquet')
    lens_background = lens_background[lens_background['months'].eq('late_winter') & lens_background['spice_tolerance'].eq(
        float(wm_cfg['surface_spice_tolerance']))]
    bootstrap_records = effects.loc[effects['outcome'].eq('profile'), ['queue', 'outcome', 'scope', 'threshold_umol_kg']
                                + [col for col in effects if '_bootstrap_' in col]].copy()
    anchor_dates = queue.loc[queue['role'].eq('anchor')].set_index('profile_number')['date']
    regional_full, regional_anchors = _regional_core_oxygen_tables(sets, lens_background, wm_cfg['regional_boxes'],
                                                              anchor_dates)
    regional = regional_full.drop(columns='core_sigma0')
    polarity_dir = cfg.output_dir('argo_do_occurrence_by_polarity', region_slug)
    polarity_or_raw = pd.read_parquet(polarity_dir / 'argo_do_polarity_odds_ratios.parquet')
    polarity_cfg = _argo_do_polarity_config()
    polarity_relative_raw = pd.read_parquet(polarity_dir / 'argo_do_polarity_relative_occurrence.parquet')
    polarity_or, polarity_mixed, polarity_groups = _polarity_si_tables(
        polarity_or_raw, polarity_relative_raw, polarity_cfg, float(circle_enlargement_factor))
    polarity_world = polarity_relative_raw[polarity_relative_raw['scope'].eq('Global')]
    scv_counts = polarity_world[polarity_world['group'].eq('scv')].iloc[0]
    surface_counts = polarity_world[polarity_world['group'].eq('all')
                                    & np.isclose(polarity_world['radius'], circle_enlargement_factor)].iloc[0]
    eke_cfg = _argo_local_eke_config()
    eke_effects = pd.read_parquet(cfg.output_dir('argo_local_eke', region_slug) / 'argo_local_eke_effects.parquet')
    local_eke_full = _local_eke_si_table(eke_effects, float(eke_cfg['latitude_split_deg']))
    local_eke = local_eke_full.drop(columns=['mh_or', 'or_ci'])

    def select(frame: pd.DataFrame, outcome: str, scope: str) -> pd.DataFrame:
        return frame[frame['outcome'].eq(outcome) & frame['scope'].eq(scope)]

    main = pd.DataFrame(
        _matched_effect_rows(select(effects, 'profile', 'Global'), 'sample', 'All sets')
        + _matched_effect_rows(select(effects, 'profile', 'Global excluding KE'), 'sample', 'Excluding KE')
        + _matched_effect_rows(select(effects, 'profile', 'KE'), 'sample', 'KE only')
    )
    common = pd.DataFrame(
        _matched_effect_rows(select(levels, level_operator, 'Global'), 'sample', 'All sets')
        + _matched_effect_rows(select(levels, level_operator, 'Global excluding KE'), 'sample', 'Excluding KE')
    )
    in_search_layer = int(((common_levels >= cfg.anomaly_min_depth) & (common_levels <= cfg.anomaly_max_depth)).sum())
    peak_rules_header = ['Rule', 'ΔDO threshold (μmol kg⁻¹)', 'Profiles with anomalies', 'KE share (%)',
                         'Lowest EKE quintile (%)', 'Highest EKE quintile (%)', 'Anchors/controls positive',
                         'Matched OR (anchor-float 95% interval)']
    contrast_header = ['Group', 'Sets (anchor floats)', 'Oxygen contrast (μmol kg⁻¹)', 'Anchors above controls (%)']
    decomposition_header = ['Group', 'Sets (anchor floats)', 'Saturation oxygen contrast (μmol kg⁻¹)',
                            'AOU contrast (μmol kg⁻¹)', 'Anchors with lower AOU than controls (%)']
    regional_header = ['Region', 'Type', 'Sets (anchor floats)', 'Median oxygen contrast (μmol kg⁻¹)',
                       'Anchors above controls', 'Median AOU contrast (μmol kg⁻¹)']
    regional_anchor_header = ['Float', 'Date', 'Type', 'Position', 'Core σ0 (kg m⁻³)', 'Oxygen contrast (μmol kg⁻¹)',
                              'AOU contrast (μmol kg⁻¹)', 'Surface-match center']
    def degree(value: float, positive: str, negative: str) -> str:
        return '0°' if value == 0 else f"{abs(value):g}°{positive if value > 0 else negative}"

    box_text = ' | '.join(
        f"{name} {degree(lon0, 'E', 'W')}–{degree(lon1, 'E', 'W')}, {degree(lat0, 'N', 'S')}–{degree(lat1, 'N', 'S')}"
        for name, (lon0, lon1, lat0, lat1) in wm_cfg['regional_boxes'].items())

    strata_labels = list(dict.fromkeys(polarity_mixed['strata']))
    polarity_or_header = ['Scope', 'ΔDO threshold (μmol kg⁻¹)', 'Anticyclones positive/total (%)',
                          'Cyclones positive/total (%)', *[f'MH OR (95% interval), {label}' for label in strata_labels]]
    mixed_text = ' | '.join(
        f"{label} " + ', '.join(f"{r.scope} {r.mixed_strata_pct}%" for r in polarity_mixed[polarity_mixed['strata'].eq(label)].itertuples())
        for label in strata_labels)
    polarity_groups_header = ['Sample', 'Group', 'ΔDO threshold (μmol kg⁻¹)', 'Profiles', 'With anomalies', 'Expected',
                              'Observed/expected (95% interval)']
    local_eke_header = ['Sample', 'ΔDO threshold (μmol kg⁻¹)', 'With anomalies (floats)', 'Without anomalies',
                        'Locally elevated, with anomalies (%)', 'Locally elevated, without anomalies (%)',
                        'Relative increase (%)']

    def markdown_table(header: list[str], frame: pd.DataFrame, blank_repeats: int = 0) -> str:
        lines = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join(['---'] * len(header)) + '|']
        last = None
        for row in frame.itertuples(index=False):
            cells = [str(v) for v in row]
            shown = ['' if last is not None and k < blank_repeats and cells[:k + 1] == last[:k + 1] else cell
                     for k, cell in enumerate(cells)]
            lines.append('| ' + ' | '.join(shown) + ' |')
            last = cells
        return '\n'.join(lines)

    markdown = '\n\n'.join([
        '# Supplementary tables',
        '## Table S1. Matched comparisons',
        'The profile outcome uses the largest qualifying oxygen peak. When fewer than all bootstrap '
        'draws have defined odds ratios, n reports the number used. Zero and infinite estimates are retained.',
        _matched_effect_markdown(main, 'sample', 'Sample'),
        '## Table S2. Local eddy kinetic energy',
        f"Elevated EKE exceeds the mean for the same calendar window in other years within a 1° box "
        f"and ±{eke_cfg['window_half_days']} days. Within {eke_cfg['stratum_cell_deg']:g}° cells and seasons, "
        "weight negative profiles by the distribution of positive profiles in shared strata. "
        f"Intervals use {int(eke_effects['bootstrap_draws'].iloc[0]):,} float resamples.",
        markdown_table(local_eke_header, local_eke, blank_repeats=1),
        '## Table S3. Observed and expected peak counts',
        f"Each {polarity_cfg['stratum_cell_deg']:g}° cell and season contributes its group size times the "
        "occurrence rate among eligible profiles without a catalog link. "
        f"Background coverage includes {int(scv_counts['profiles_with_reference'])} of "
        f"{int(scv_counts['profiles'])} SCV profiles. The polarity comparison includes "
        f"{int(surface_counts['profiles'] - surface_counts['profiles_with_reference'])} additional surface "
        "eddy profiles without this reference.",
        markdown_table(polarity_groups_header, polarity_groups, blank_repeats=2),
        '## Table S4. Peak detection and sampling sensitivity',
        f"(a) Apply each rule to the strongest peak only in {int(peak_rule_counts['profiles']):,} eligible "
        "profiles. The EKE columns refer to the lowest and highest quintiles in 2002–2022. "
        f"Matched estimates use {int(peak_rule_counts['n_matched_sets'])} anchors and "
        f"{int(peak_rule_counts['n_control_profiles'])} controls.",
        markdown_table(peak_rules_header, peak_rules, blank_repeats=1),
        f'(b) Repeat detection on the common grid of {len(common_levels)} levels using {level_operator} '
        f'with {in_search_layer} levels in the search interval. Matched sets are unchanged.',
        _matched_effect_markdown(common, 'sample', 'Sample'),
        '## Table S5. Oxygen contrasts at core density',
        '(a) Anchor minus the mean of its matched controls on the core isopycnal. '
        'Intervals use resampling by anchor float.',
        markdown_table(contrast_header, contrast),
        '(b) Oxygen saturation and apparent oxygen utilization contributions (δO₂ = δO₂,sat − δAOU).',
        markdown_table(decomposition_header, decomposition),
        '## Table S6. Regional core oxygen contrasts',
        f'Regions (longitude and latitude) include {box_text} and the KE box used in matching. '
        'The counts and medians include only sets with a valid contrast at core density.',
        markdown_table(regional_header, regional),
        '## Data S1. Matched anchors with ΔDO ≥ 20 μmol kg⁻¹',
        f'The accompanying CSV lists all {len(positive)} profiles with lens bounds and peak and core properties.',
        f'## Text S1. Anchors in {regional_anchors["region"].iloc[0]}',
        'The surface analog centroid weights matching cells by the cosine of latitude and uses '
        'a circular mean for longitude. It describes similar winter surface waters.',
        markdown_table(regional_anchor_header, regional_anchors.drop(columns='region')),
        '## Text S1. Anticyclones and cyclones',
        f'Mantel–Haenszel odds ratios within {circle_enlargement_factor:g} effective radii. '
        f"Intervals use {int(polarity_or_raw['bootstrap_draws'].iloc[0]):,} float resamples. "
        f'Profile shares in strata containing both polarities are {mixed_text}.',
        markdown_table(polarity_or_header, polarity_or, blank_repeats=1),
    ]) + '\n'
    out_dir = Path(output_dir) if output_dir is not None else cfg.output_dir('export_scv_matched_effect_tables',
                                                                             region_slug)
    tables = {
        'matched_results': main, 'local_eke_latitude_full': local_eke_full,
        'robustness_peak_rules': peak_rules, 'common_grid_matched_results': common,
        'robustness_density_reference': density_reference, 'core_oxygen_contrast': contrast,
        'core_oxygen_decomposition': decomposition, 'positive_anchors': positive_table,
        'core_oxygen_contrast_full': contrast_full, 'regional_core_oxygen_full': regional_full,
        'bootstrap_records': bootstrap_records, 'matching_summary': _scv_matching_summary(
            pd.read_parquet(_scv_matched_queue_path(region_slug))),
        'positive_anchor_records': positive, 'core_detection_records': core_records, 'regional_core_oxygen': regional, 'regional_anchor_details': regional_anchors,
        'polarity_odds_ratios': polarity_or, 'polarity_relative_groups': polarity_groups,
        'local_eke_latitude': local_eke,
    }
    if save_data:
        _journal_write_sources(out_dir, tables)
        (out_dir / 'matched_effect_tables.md').write_text(markdown, encoding='utf-8')
        print(f'[*] Matched-effect tables saved to {out_dir}')
    return {**tables, 'markdown': markdown, 'output_dir': str(out_dir)}


def _core_oxygen_decomposition_table(summary: pd.DataFrame) -> pd.DataFrame:
    labels = {'all': 'All anchors', 'minty': 'Minty', 'spicy': 'Spicy', 'minty − spicy': 'Minty − spicy'}

    def interval(row: pd.Series) -> str:
        return f"{row['median']:.1f} ({row['ci_low']:.1f} to {row['ci_high']:.1f})".replace('-', '−')

    o2sat = summary[summary['quantity'] == 'o2sat_contrast_isopycnal'].set_index('group')
    aou = summary[summary['quantity'] == 'aou_contrast_isopycnal'].set_index('group')
    return pd.DataFrame([{
        'group': label, 'sets': f"{int(aou.loc[group, 'n_sets'])} ({int(aou.loc[group, 'n_anchor_platforms'])})",
        'o2sat_contrast_umol_kg': interval(o2sat.loc[group]), 'aou_contrast_umol_kg': interval(aou.loc[group]),

        'aou_below_controls_pct': ('' if pd.isna(aou.loc[group, 'fraction_positive'])
                                   else f"{100 * (1 - aou.loc[group, 'fraction_positive']):.0f}"),
    } for group, label in labels.items()])


def _positive_anchor_display_table(positive: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        'float': positive['float'], 'date': positive['date'], 'region': positive['region'], 'type': positive['type'],
        'maximum_in_lens': positive['maximum_in_lens'].map({True: 'yes', False: 'no'}),
        'core_oxygen_contrast_umol_kg': positive['core_oxygen_contrast_umol_kg'].map(lambda v: _unicode_signed(v, 1)),
        'peak_oxygen_contrast_umol_kg': positive['peak_oxygen_contrast_umol_kg'].map(lambda v: _unicode_signed(v, 1)),
        'peak_aou_contrast_umol_kg': positive['peak_aou_contrast_umol_kg'].map(lambda v: _unicode_signed(v, 1)),
        'peak_spiciness_contrast_kg_m3': positive['peak_spiciness_contrast_kg_m3'].map(lambda v: _unicode_signed(v, 3)),
    })


def _sets_in_box(sets: pd.DataFrame, bounds) -> pd.Series:
    lon_min, lon_max, lat_min, lat_max = (float(v) for v in bounds)
    lon_ok = _region_lon_mask(sets['lon'].to_numpy(float), lon_min, lon_max)
    return pd.Series(lon_ok, index=sets.index) & sets['lat'].between(lat_min, lat_max)


def _regional_core_oxygen_tables(sets: pd.DataFrame, lens_background: pd.DataFrame, boxes: dict,
                                 anchor_dates: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Count sets only where oxygen at core density can be compared."""

    sets = sets.dropna(subset=['do_contrast_isopycnal'])
    masks = [(name, _sets_in_box(sets, bounds)) for name, bounds in boxes.items()] + [('KE box', sets['region'].eq('KE box'))]
    rows = []
    for name, mask in masks:
        for kind, frame in sets[mask].groupby('type', sort=True):
            rows.append({
                'region': name, 'type': kind,
                'sets': f"{len(frame)} ({frame['anchor_platform_number'].nunique()})",
                'oxygen_contrast_umol_kg': _unicode_signed(frame['do_contrast_isopycnal'].median(), 1),
                'anchors_above_controls': f"{int((frame['do_contrast_isopycnal'] > 0).sum())}/{len(frame)}",
                'aou_contrast_umol_kg': _unicode_signed(frame['aou_contrast_isopycnal'].median(), 1),
                'core_sigma0': f"{frame['sigma0_core'].min():.2f}–{frame['sigma0_core'].max():.2f}",
            })

    def position(lat: float, lon: float) -> str:
        return f"{abs(lat):.1f}°{'N' if lat >= 0 else 'S'}, {abs(lon):.1f}°{'E' if lon >= 0 else 'W'}"

    local = (sets[masks[0][1]].merge(lens_background[['match_set_id', 'lens_mean_abs_lat', 'lens_mean_lon']],
                                     on='match_set_id', how='left').sort_values(['type', 'sigma0_core']))
    local_rows = [{
        'region': masks[0][0], 'float': int(row.anchor_platform_number),
        'date': f'{pd.Timestamp(anchor_dates.loc[int(row.anchor_profile_number)]):%Y-%m-%d}', 'type': row.type,
        'position': position(row.lat, row.lon), 'core_sigma0': f'{row.sigma0_core:.2f}',
        'oxygen_contrast_umol_kg': _unicode_signed(row.do_contrast_isopycnal, 1),
        'aou_contrast_umol_kg': _unicode_signed(row.aou_contrast_isopycnal, 1),
        'surface_match_center': ('' if pd.isna(row.lens_mean_lon)
                                 else position(np.sign(row.lat) * row.lens_mean_abs_lat, row.lens_mean_lon)),
    } for row in local.itertuples()]
    return pd.DataFrame(rows), pd.DataFrame(local_rows)


def _polarity_si_tables(odds_ratios: pd.DataFrame, relative: pd.DataFrame, cfg: dict, association_radius: float
                        ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    labels = {
        'cell_season': f"{float(cfg['stratum_cell_deg']):g}° cell × season",
        'fine_cell_season': f"{float(cfg['fine_cell_deg']):g}° cell × season",
        'cell_season_year': f"{float(cfg['stratum_cell_deg']):g}° cell × season × year",
    }

    def rate(positives: int, total: int) -> str:
        return f'{positives:,}/{total:,} ({100 * positives / total:.1f})'

    scopes = ['Global', 'KE', 'Outside KE']
    rows = []
    for scope in scopes:
        for threshold, frame in odds_ratios[odds_ratios['scope'].eq(scope)].groupby('threshold_umol_kg', sort=True):
            frame = frame.set_index('strata')
            counts = frame[['anticyclonic_positives', 'anticyclonic_profiles', 'cyclonic_positives', 'cyclonic_profiles']]
            if len(counts.drop_duplicates()) != 1:
                raise ValueError(f'{scope} ΔDO{threshold:g}: polarity counts differ across stratifications')
            first = counts.iloc[0]
            rows.append({
                'scope': scope, 'threshold': int(threshold),
                'anticyclones': rate(int(first['anticyclonic_positives']), int(first['anticyclonic_profiles'])),
                'cyclones': rate(int(first['cyclonic_positives']), int(first['cyclonic_profiles'])),
                **{f'or_{strata}': f"{frame.loc[strata, 'mh_or']:.2f} "
                                   f"({_format_or_interval(frame.loc[strata, 'or_ci_low'], frame.loc[strata, 'or_ci_high'])})"
                   for strata in labels},
            })
    or_table = pd.DataFrame(rows)
    mixed = odds_ratios.groupby(['strata', 'scope'])['share_in_mixed_strata'].agg(['min', 'max'])
    if not np.allclose(mixed['min'], mixed['max']):
        raise ValueError('Mixed-stratum shares differ across thresholds')
    mixed_shares = pd.DataFrame([{'strata': labels[strata], 'scope': scope,
                                  'mixed_strata_pct': f"{100 * mixed.loc[(strata, scope), 'min']:.0f}"}
                                 for strata in labels for scope in scopes])
    names = {'cyclonic': 'Cyclones', 'all': 'All surface eddies', 'anticyclonic': 'Anticyclones', 'scv': 'SCVs'}

    def counts(r) -> dict:
        expected = r.expected_anomaly_profiles
        return {'profiles': f'{r.profiles_with_reference:,}', 'anomaly_profiles': f'{r.anomaly_profiles:,}',

                'expected_anomaly_profiles': f'{expected:,.1f}' if expected >= 1 else f'{expected:.2f}',
                'observed_over_expected': f'{r.observed_over_expected:.2f} '
                                          f'({_format_or_interval(r.ci_low, r.ci_high)})'}

    grouped = relative[np.isclose(relative['radius'].to_numpy(float), association_radius)
                       | relative['group'].eq('scv').to_numpy()]
    grouped = grouped.assign(order=grouped['group'].map(list(names).index),
                             scope_order=grouped['scope'].map(scopes.index))
    grouped = grouped.sort_values(['scope_order', 'order', 'threshold_umol_kg'])
    groups_table = pd.DataFrame([{'sample': r.scope, 'group': names[r.group], 'threshold': int(r.threshold_umol_kg),
                                  **counts(r)} for r in grouped.itertuples()])
    return or_table, mixed_shares, groups_table


def _local_eke_si_table(effects: pd.DataFrame, split: float) -> pd.DataFrame:
    def number(value: float) -> str:
        return '∞' if np.isposinf(value) else f'{value:.1f}'.replace('-', '−')

    groups = ['Global', 'KE', 'Outside KE', f'Outside KE, equatorward of {split:g}°', f'Outside KE, poleward of {split:g}°']
    main = effects[effects['variant'].eq('main')].set_index(['group', 'threshold_umol_kg'])
    rows = []
    for group in groups:
        for threshold in sorted(effects['threshold_umol_kg'].unique()):
            r = main.loc[(group, threshold)]
            estimable = pd.notna(r['relative_increase_ci_low'])
            rows.append({
                'group': group, 'threshold': f'{threshold:g}',
                'with_anomalies': f"{int(r['matched_positives']):,} ({int(r['matched_positive_floats']):,})",
                'without_anomalies': f"{int(r['matched_negatives']):,}",
                'elevated_with_pct': number(100 * r['share_elevated_positive']),
                'elevated_without_pct': number(100 * r['share_elevated_negative']),
                'relative_increase_pct': (
                    f"{number(r['relative_increase_pct'])} ({number(r['relative_increase_ci_low'])} to "
                    f"{number(r['relative_increase_ci_high'])})" if estimable else f"{number(r['relative_increase_pct'])} (NE)"),
                'mh_or': f"{r['mh_or']:.2f}", 'or_ci': _format_or_interval(r['or_ci_low'], r['or_ci_high']),
            })
    return pd.DataFrame(rows)


def _peak_rule_table(summary: pd.DataFrame, matched: pd.DataFrame) -> pd.DataFrame:
    def odds(value: float) -> str:
        return '∞' if not np.isfinite(value) else f'{value:.2f}'

    matched = matched[matched['scope'].eq('Global')].set_index(['variant', 'threshold_umol_kg'])
    rows = []
    for r in summary.itertuples(index=False):
        m = matched.loc[(r.variant, r.threshold_umol_kg)]
        rows.append({
            'rule': r.label, 'threshold': int(r.threshold_umol_kg), 'anomaly_profiles': f'{r.anomaly_profiles:,}',
            'ke_share_pct': f'{100 * r.ke_share:.1f}', 'lowest_eke_bin_pct': f'{100 * r.lowest_eke_bin_rate:.2f}',
            'highest_eke_bin_pct': f'{100 * r.highest_eke_bin_rate:.2f}',
            'anchors_controls_positive': f"{int(m['scv_numerator'])}/{int(m['control_numerator'])}",
            'matched_or': (f"{odds(m['matched_mantel_haenszel_or'])} ("
                           f"{_format_or_interval(m['anchor_platform_bootstrap_ci_low_raw'], m['anchor_platform_bootstrap_ci_high_raw'])})"),
        })
    return pd.DataFrame(rows)


def _density_reference_table(density: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([{
        'threshold': int(r.threshold_umol_kg), 'anomaly_profiles': f'{r.anomaly_profiles:,}',
        'recomputed': f'{r.recomputed:,}',
        'still_at_threshold': f'{r.still_at_threshold:,} ({100 * r.still_at_threshold / r.recomputed:.1f})',
        'median_amplitude_ratio': f'{r.median_amplitude_ratio:.3f}',
    } for r in density.itertuples(index=False)])
