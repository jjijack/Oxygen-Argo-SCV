"""Match SCV profiles to controls and group sets that share floats for resampling."""

import gsw
import numpy as np
import pandas as pd

from oxygen.argo.catalog import _do_threshold_anomaly_lookup, build_argo_profile_eligibility_table
from oxygen.argo.glorys import sample_glorys_eke_at_profiles
from oxygen.argo.meta import build_argo_meta_radius_distance_table
from oxygen.argo.occurrence import _argo_qualified_profile_mask
from oxygen.argo.scv.identity import _scv_link_path
from oxygen.core.config import (_SCV_CORE_GAP_PROFILES, _mccoy_scv_csv,
                                _scv_matched_control_config, circle_enlargement_factor)
from oxygen.core.detection import _format_detection_value, DetectionConfig
from oxygen.core.geo import _vector_great_circle_distance_km
from oxygen.core.region import _current_region_key
from oxygen.core.stats import _mantel_haenszel_from_strata


def _covers_core(frame, depth, margin):
    return (frame.clean_min_depth_m <= depth - margin) & (frame.clean_max_depth_m >= depth + margin)


def _rank_controls(anchor, pool, cfg):
    """Rank a single basin, KE and EKE stratum using cleaned joint coverage."""
    year = (pool.year.astype(float) - anchor.year).abs()
    month = (pool.month.astype(float) - anchor.month).abs()
    month = np.minimum(month, 12 - month)
    depth = (pool.clean_max_depth_m - anchor.clean_max_depth_m).abs()
    near = ((year <= cfg['year_caliper']) & (month <= cfg['month_caliper'])
            & (depth <= cfg['max_depth_caliper_m'])
            & _covers_core(pool, anchor.core_depth_m, cfg['core_depth_margin_m']))
    rows = pool.loc[near].copy()
    rows['match_distance_km'] = _vector_great_circle_distance_km(
        anchor.lon, anchor.lat, rows.lon.to_numpy(float), rows.lat.to_numpy(float))
    rows = rows.loc[rows.match_distance_km <= cfg['spatial_caliper_km']].copy()
    rows['match_year_delta'] = year.loc[rows.index]
    rows['match_month_delta'] = month.loc[rows.index]
    rows['match_max_depth_delta_m'] = depth.loc[rows.index]
    rows['match_log_eke_delta'] = (np.log1p(rows.mean_eke * 1e4) - np.log1p(anchor.mean_eke * 1e4)).abs()
    rows['match_score'] = (
        (rows.match_distance_km / cfg['spatial_caliper_km']) ** 2
        + (rows.match_year_delta / cfg['year_caliper']) ** 2
        + (rows.match_month_delta / cfg['month_caliper']) ** 2
        + (rows.match_max_depth_delta_m / cfg['max_depth_caliper_m']) ** 2
        + (rows.match_log_eke_delta / cfg['eke_log_scale']) ** 2
    )
    return rows.sort_values(['match_score', 'match_log_eke_delta', 'Profile_number'])


def _allocate(anchors, controls, cfg):
    """Serve anchors with fewer eligible floats first. Reuse no profile across sets."""
    keys = ['basin', 'is_ke', 'eke_quantile_bin']
    pools = {key: group for key, group in controls.groupby(keys, sort=False)}
    ranked = {}
    for a in anchors.itertuples():
        pool = pools.get((a.basin, a.is_ke, a.eke_quantile_bin), controls.iloc[:0])
        ranked[a.Profile_number] = _rank_controls(a, pool, cfg)
    counts = {pn: rows.platform_number.nunique() for pn, rows in ranked.items()}
    anchors = anchors.assign(eligible_candidates=anchors.Profile_number.map(counts))
    anchors = anchors.sort_values(['eligible_candidates', 'Profile_number'])
    used, sets, matched = set(), [], {}
    for idx, a in anchors.iterrows():
        rows = ranked[a.Profile_number]
        rows = rows.loc[~rows.Profile_number.isin(used)]
        selected = rows.drop_duplicates('platform_number').head(cfg['controls_per_scv'])
        matched[a.Profile_number] = len(selected)
        if selected.empty:
            continue
        used.update(selected.Profile_number)
        anchor_row = anchors.loc[[idx]].copy()
        for name in selected.columns:
            if name.startswith('match_'):
                anchor_row[name] = 0.
        members = pd.concat([anchor_row, selected], ignore_index=True)
        members['is_scv'] = members.Profile_number.eq(a.Profile_number)
        members['match_set_id'] = f'{a.year}:{a.Profile_number}'
        members['eligible_candidates'] = a.eligible_candidates
        members['n_controls_matched'] = len(selected)
        for name in ('Profile_number', 'platform_number', 'year', 'month', 'lon', 'lat', 'basin',
                     'is_ke', 'core_pressure_db', 'core_depth_m', 'catalog_row_id', 'scv_type'):
            members['anchor_' + name.lower()] = a[name]
        sets.append(members)
    anchors['n_controls_matched'] = anchors.Profile_number.map(matched)
    queue = pd.concat(sets, ignore_index=True)
    for name in ('spatial_caliper_km', 'year_caliper', 'month_caliper', 'max_depth_caliper_m',
                 'core_depth_margin_m', 'eke_log_scale'):
        queue[name] = cfg[name]
    return queue, anchors


def build_scv_matched_control_cohort():
    """Choose comparison profiles using only sampling, location, date and background EKE."""
    cfg = _scv_matched_control_config()
    slug = _current_region_key()
    profiles = sample_glorys_eke_at_profiles(build_argo_profile_eligibility_table())
    reference = profiles.loc[profiles.do_evaluable & np.isfinite(profiles.mean_eke)
                             & (profiles.mean_eke >= 0), 'mean_eke']
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, cfg['eke_quantile_bins'] + 1)))
    profiles['eke_quantile_bin'] = pd.cut(profiles.mean_eke, edges, labels=False, include_lowest=True)
    ready = _argo_qualified_profile_mask(profiles) & profiles.mccoy_eligible_proxy
    profiles = profiles.loc[ready & profiles.eke_quantile_bin.notna()].copy()
    links = pd.read_parquet(_scv_link_path(slug)).rename(
        columns={'profile_number': 'Profile_number', 'mccoy_core_pressure_db': 'core_pressure_db'})
    anchors = profiles.merge(links[['Profile_number', 'catalog_row_id', 'core_pressure_db', 'scv_type']],
                             on='Profile_number', validate='one_to_one')
    anchors = anchors.loc[~anchors.Profile_number.isin(_SCV_CORE_GAP_PROFILES)].copy()
    anchors['core_depth_m'] = -gsw.z_from_p(anchors.core_pressure_db.to_numpy(float), anchors.lat.to_numpy(float))
    anchors = anchors.loc[_covers_core(anchors, anchors.core_depth_m, cfg['core_depth_margin_m'])]
    floats = pd.read_csv(_mccoy_scv_csv, usecols=['Platform']).Platform
    controls = profiles.loc[~profiles.platform_number.isin(floats)]
    queue, flow = _allocate(anchors, controls, cfg)
    queue = queue.drop(columns=['catalog_row_id', 'core_pressure_db', 'core_depth_m', 'scv_type'])
    queue['bootstrap_input_order'] = np.arange(len(queue))
    meta = build_argo_meta_radius_distance_table()
    inside = meta.meta_catalog_covered & meta.nearest_meta_radius_ratio.le(circle_enlargement_factor)
    queue['in_meta_eddy'] = queue.Profile_number.isin(meta.loc[inside, 'Profile_number'])
    peaks, _ = _do_threshold_anomaly_lookup((20, 35, 50), start_year=2002, end_year=2023,
                                             anomaly_min_depth=300, region_slug=slug)
    for threshold, table in peaks.items():
        tag = _format_detection_value(threshold)
        queue[f'has_delta_do_{tag}'] = queue.Profile_number.isin(table.index)
        queue[f'delta_do_value_{tag}'] = queue.Profile_number.map(table.delta_do)
        queue[f'delta_do_peak_depth_m_{tag}'] = queue.Profile_number.map(table.depth)
    queue = queue.rename(columns={'Profile_number': 'profile_number',
                                  'n_search_layer_levels': 'n_clean_common_levels_300_1000'})
    directory = DetectionConfig().output_dir('scv_matched_control', slug)
    directory.mkdir(parents=True, exist_ok=True)
    flow.to_parquet(directory / 'anchor_flow.parquet', index=False)
    queue.to_parquet(directory / 'cohort.parquet', index=False)
    print(f'{queue.is_scv.sum()} of {len(flow)} anchors paired with {(~queue.is_scv).sum()} controls')
    return directory / 'cohort.parquet'


def _matched_set_cells(frame: pd.DataFrame, outcome_col: str) -> pd.DataFrame:
    rows = []
    for match_set_id, group in frame.groupby('match_set_id', sort=False):
        scv = group[group['is_scv'].astype(bool)]
        controls = group[~group['is_scv'].astype(bool)]
        if len(scv) != 1 or controls.empty:
            continue
        scv_value = bool(scv.iloc[0][outcome_col])
        control_values = controls[outcome_col].fillna(False).astype(bool)
        rows.append({
            'match_set_id': match_set_id,
            'anchor_platform_number': int(scv.iloc[0]['anchor_platform_number']),
            'a': int(scv_value),
            'b': int(not scv_value),
            'c': int(control_values.sum()),
            'd': int((~control_values).sum()),
            'n': int(1 + len(control_values)),
        })
    return pd.DataFrame(rows)


def _matched_dependency_components(frame: pd.DataFrame) -> pd.DataFrame:
    """Join sets sharing a float for the secondary cluster bootstrap."""
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: str, right: str) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    set_anchor_nodes: dict[str, str] = {}
    for match_set_id, group in frame.groupby('match_set_id', sort=False):
        scv = group[group['is_scv'].astype(bool)]
        controls = group[~group['is_scv'].astype(bool)]
        if len(scv) != 1 or controls.empty:
            continue
        anchor_node = f'platform:{int(scv.iloc[0]["anchor_platform_number"])}'
        set_anchor_nodes[str(match_set_id)] = anchor_node
        find(anchor_node)
        control_platforms = pd.to_numeric(
            controls['platform_number'], errors='coerce'
        ).dropna().astype(int).unique()
        for platform in control_platforms:
            union(anchor_node, f'platform:{int(platform)}')

    roots = sorted({find(node) for node in set_anchor_nodes.values()})
    root_codes = {root: index for index, root in enumerate(roots)}
    return pd.DataFrame([
        {
            'match_set_id': match_set_id,
            'dependency_component': int(root_codes[find(anchor_node)]),
        }
        for match_set_id, anchor_node in set_anchor_nodes.items()
    ])


def _bootstrap_matched_or_by_cluster(
    cells: pd.DataFrame,
    *,
    cluster_col: str,
    iterations: int,
    random_seed: int,
) -> tuple[float, float, int, int, int]:
    """Resample complete clusters and count undefined, zero and infinite odds ratios."""
    if cells.empty or int(iterations) <= 0:
        return np.nan, np.nan, 0, 0, 0
    if cluster_col not in cells.columns:
        raise ValueError(f'Matched cells lack bootstrap cluster column: {cluster_col}')
    clusters = pd.unique(cells[cluster_col])
    if len(clusters) < 2:
        return np.nan, np.nan, 0, 0, 0
    cluster_codes = pd.Categorical(
        cells[cluster_col], categories=clusters
    ).codes
    rng = np.random.default_rng(int(random_seed))
    counts = cells[['a', 'b', 'c', 'd']].to_numpy(float).T
    estimates = []
    for _ in range(int(iterations)):
        sampled = rng.integers(0, len(clusters), size=len(clusters))
        multiplicity = np.bincount(sampled, minlength=len(clusters)).astype(float)
        weights = multiplicity[cluster_codes]
        estimate = _mantel_haenszel_from_strata(*counts, weights=weights)
        if not np.isnan(estimate):
            estimates.append(float(estimate))
    if not estimates:
        return np.nan, np.nan, 0, 0, 0
    estimates_array = np.asarray(estimates, dtype=float)
    zero_draws = int(np.count_nonzero(estimates_array == 0.0))
    infinite_draws = int(np.count_nonzero(np.isposinf(estimates_array)))
    low = np.quantile(estimates_array, 0.025, method='lower')
    high = np.quantile(estimates_array, 0.975, method='higher')
    return (
        float(low),
        float(high),
        int(len(estimates_array)),
        zero_draws,
        infinite_draws,
    )


def _scv_matched_scope_mask(anchor_rows: pd.DataFrame, scope: str) -> pd.Series:
    if scope == 'Global':
        return pd.Series(True, index=anchor_rows.index)
    if scope == 'KE':
        return anchor_rows['anchor_is_ke']
    if scope == 'Global excluding KE':
        return ~anchor_rows['anchor_is_ke']
    raise ValueError(f'Unsupported matched-control scope: {scope}')
