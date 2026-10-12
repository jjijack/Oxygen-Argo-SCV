"""Oxygen peak occurrence by region and eddy setting."""

from pathlib import Path

import numpy as np
import pandas as pd

from oxygen.argo.catalog import _do_threshold_anomaly_lookup, build_argo_profile_eligibility_table
from oxygen.argo.euler import _eke_quintile_edges, build_do_threshold_eke_binned_summary
from oxygen.argo.glorys import load_glorys_eke_native, remap_glorys_eke_to_euler_grid
from oxygen.argo.meta import build_argo_meta_radius_distance_table
from oxygen.argo.scv.identity import load_scv_profile_identity
from oxygen.core.config import _SCV_CORE_GAP_PROFILES, circle_enlargement_factor, glorys_processed_root
from oxygen.core.detection import _format_detection_value, DetectionConfig
from oxygen.core.region import _current_region_key


def summarize_argo_do_occurrence_by_eke(
    start_year: int = 2002,
    end_year: int = 2022,
    thresholds: tuple[float, ...] = (20.0, 35.0, 50.0),
    anomaly_min_depth: float = 300.0,
    eke_file_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    save_data: bool = True,
) -> pd.DataFrame:
    """Pool profile counts across cells in each climatological EKE quintile."""

    region_slug = _current_region_key()
    eke_path = Path(eke_file_path) if eke_file_path is not None else glorys_processed_root / 'eke.zarr'
    eke_euler = remap_glorys_eke_to_euler_grid(
        load_glorys_eke_native(eke_path, include_count=False), grid_step_deg=1.0, method='linear'
    )
    edges = _eke_quintile_edges(eke_euler, start_year, end_year)
    cfg = DetectionConfig(anomaly_min_depth=anomaly_min_depth)
    profiles = pd.read_parquet(cfg.output_dir('argo_do_occurrence', region_slug)
                               / 'argo_do_occurrence_profiles.parquet')
    selected = profiles.loc[profiles.year.between(start_year, end_year)]
    table = build_do_threshold_eke_binned_summary(selected, eke_euler, thresholds, edges)
    if save_data:
        out_dir = (Path(output_dir) if output_dir is not None
                   else DetectionConfig().output_dir('argo_do_occurrence_eke', region_slug))
        out_dir.mkdir(parents=True, exist_ok=True)
        table.to_parquet(out_dir / 'argo_do_occurrence_eke_bins.parquet', index=False)
        print(f'[*] Argo ΔDO occurrence by EKE saved: {out_dir / "argo_do_occurrence_eke_bins.parquet"}')
    return table


def _argo_qualified_profile_mask(eligibility: pd.DataFrame) -> pd.Series:
    """Require a successful cleaning pass and at least one level inside the search interval."""
    return (
        eligibility['detector_preprocessed'].fillna(False).astype(bool)
        & pd.to_numeric(eligibility['n_search_layer_levels'], errors='coerce').ge(1)
    )


_ARGO_OCCURRENCE_REGIONS = ('KE', 'Pacific excluding KE', 'Southern Ocean', 'Atlantic', 'Indian', 'Arctic')


def _argo_occurrence_region(basin: pd.Series, is_ke: pd.Series) -> pd.Series:
    region = basin.astype(str).replace({'Pacific': 'Pacific excluding KE', 'SO': 'Southern Ocean'})
    return region.mask(is_ke.fillna(False).astype(bool), 'KE')


def build_argo_do_occurrence_table(
    start_year: int = 2002,
    end_year: int = 2023,
    thresholds: tuple[float, ...] = (20.0, 35.0, 50.0),
    anomaly_min_depth: float = 300.0,
    output_dir: str | Path | None = None,
    save_data: bool = True,
) -> dict:
    """Count each eligible cast once per threshold and retain independent META and SCV flags."""

    region_slug = _current_region_key()
    eligibility = build_argo_profile_eligibility_table(
        baseline_start_year=int(start_year), baseline_end_year=int(end_year),
        anomaly_min_depth=float(anomaly_min_depth),
    )
    profiles = eligibility.loc[
        _argo_qualified_profile_mask(eligibility),
        ['Profile_number', 'date', 'year', 'lon', 'lat', 'platform_number', 'basin', 'is_ke', 'n_search_layer_levels'],
    ].reset_index(drop=True)
    profiles.insert(
        profiles.columns.get_loc('is_ke') + 1, 'region', _argo_occurrence_region(profiles['basin'], profiles['is_ke'])
    )
    meta = build_argo_meta_radius_distance_table(int(start_year), int(end_year))
    profiles = profiles.merge(
        meta[['Profile_number', 'meta_catalog_covered', 'nearest_meta_radius_ratio']],
        on='Profile_number', how='left', validate='one_to_one',
    )
    if profiles['meta_catalog_covered'].isna().any():
        raise ValueError('The META distance cache does not cover every qualified profile.')
    profiles['meta_catalog_covered'] = profiles['meta_catalog_covered'].astype(bool)
    profiles['meta_associated'] = (
        profiles['meta_catalog_covered']
        & pd.to_numeric(profiles['nearest_meta_radius_ratio'], errors='coerce').le(circle_enlargement_factor)
    )
    lookups, _ = _do_threshold_anomaly_lookup(
        list(thresholds), start_year=int(start_year), end_year=int(end_year),
        anomaly_min_depth=float(anomaly_min_depth), region_slug=region_slug,
    )
    for threshold in thresholds:
        tag = _format_detection_value(float(threshold))
        profiles[f'has_delta_do_{tag}'] = profiles['Profile_number'].isin(lookups[float(threshold)].index)
    adjudication = load_scv_profile_identity()['adjudication']
    supported = adjudication.loc[
        adjudication['current_date_position_status'].eq('metadata-supported'), 'current_profile_number'
    ].astype(int)
    profiles['scv_catalog_linked'] = profiles['Profile_number'].isin(supported)
    profiles['scv_associated'] = (
        profiles['scv_catalog_linked'] & ~profiles['Profile_number'].isin(_SCV_CORE_GAP_PROFILES)
    )

    rows = []
    for population, mask in (
        ('Global', pd.Series(True, index=profiles.index)),
        ('META', profiles['meta_associated']),
        ('SCV', profiles['scv_associated']),
    ):
        group = profiles.loc[mask]
        for threshold in thresholds:
            positive = int(group[f'has_delta_do_{_format_detection_value(float(threshold))}'].sum())
            rows.append({
                'population': population, 'threshold_umol_kg': float(threshold),
                'eligible_profiles': int(len(group)), 'anomaly_profiles': positive,
                'occurrence': positive / len(group) if len(group) else np.nan,
            })
    populations = pd.DataFrame(rows)

    flag_cols = {float(t): f'has_delta_do_{_format_detection_value(float(t))}' for t in thresholds}
    grouped = profiles.groupby(['year', 'region'])
    counts = grouped[list(flag_cols.values())].sum().join(grouped.size().rename('eligible_profiles'))
    full_index = pd.MultiIndex.from_product(
        [range(int(start_year), int(end_year) + 1), _ARGO_OCCURRENCE_REGIONS], names=['year', 'region']
    )
    counts = counts.reindex(full_index, fill_value=0).reset_index()
    regions = pd.concat([
        counts[['year', 'region', 'eligible_profiles']].assign(
            threshold_umol_kg=threshold, anomaly_profiles=counts[col].astype(int),
        )
        for threshold, col in flag_cols.items()
    ], ignore_index=True)
    regions['eligible_profiles'] = regions['eligible_profiles'].astype(int)
    regions['occurrence'] = regions['anomaly_profiles'] / regions['eligible_profiles'].where(
        regions['eligible_profiles'] > 0
    )
    regions = regions[['year', 'region', 'threshold_umol_kg', 'eligible_profiles', 'anomaly_profiles', 'occurrence']]

    out_dir = (Path(output_dir) if output_dir is not None
               else DetectionConfig().output_dir('argo_do_occurrence', region_slug))
    if save_data:
        out_dir.mkdir(parents=True, exist_ok=True)
        profiles.to_parquet(out_dir / 'argo_do_occurrence_profiles.parquet', index=False)
        populations.to_parquet(out_dir / 'argo_do_occurrence_by_population.parquet', index=False)
        regions.to_parquet(out_dir / 'argo_do_occurrence_by_region_year.parquet', index=False)
        print(f'[*] Argo ΔDO occurrence tables saved to {out_dir}')
    return {'profiles': profiles, 'populations': populations, 'regions': regions, 'output_dir': str(out_dir)}
