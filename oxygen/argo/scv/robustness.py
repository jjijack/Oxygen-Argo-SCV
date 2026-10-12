"""Peak-support, endpoint and density-reference sensitivity analyses."""

from pathlib import Path

import gsw
import numpy as np
import pandas as pd

from oxygen.argo.argo_io import load_argo_data
from oxygen.argo.catalog import _peak_path
from oxygen.argo.euler import build_do_threshold_eke_binned_summary
from oxygen.argo.glorys import load_glorys_eke_native, remap_glorys_eke_to_euler_grid
from oxygen.argo.scv.effects import _scv_matched_queue_path, _summarize_scv_matched_queue
from oxygen.core.config import _PROC_CFG, glorys_processed_root
from oxygen.core.detection import (
    DetectionConfig,
    _do_reference_delta,
    _format_detection_value,
    _prepare_do_profile_for_detection,
)
from oxygen.core.region import _current_region_key


def _argo_peak_robustness_config() -> dict:
    return _PROC_CFG['processing']['argo_peak_robustness']


def _contiguous_levels(excess: np.ndarray, index: int, level: float) -> int:
    """Count adjacent levels above the specified prominence including the peak."""
    if not excess[index] >= level:
        return 0
    low = high = index
    while low > 0 and excess[low - 1] >= level:
        low -= 1
    while high < len(excess) - 1 and excess[high + 1] >= level:
        high += 1
    return high - low + 1


def _density_delta(cast, upper, peak, lower):
    """Interpolate between the same oxygen minima in density instead of depth."""
    depth = cast.Depth.to_numpy(float)
    z = [upper, peak, lower]
    lat = cast.Latitude.to_numpy(float)
    p = gsw.p_from_z(-depth, lat)
    sa = gsw.SA_from_SP(cast.Salinity.to_numpy(float), p, cast.Longitude.to_numpy(float), lat)
    ct = gsw.CT_from_t(sa, cast.Temperature.to_numpy(float), p)
    top, target, bottom = np.interp(z, depth, gsw.sigma0(sa, ct))
    endpoints = np.array([top, bottom])
    order = np.argsort(endpoints)
    lo, hi = endpoints[order]
    if np.isclose(lo, hi) or not lo - 1e-10 <= target <= hi + 1e-10:
        return np.nan
    a, oxygen, b = np.interp(z, depth, cast.DO.to_numpy(float))
    return oxygen - np.interp(target, [lo, hi], np.array([a, b])[order])


def _argo_peak_support_table(anomalies: pd.DataFrame, cfg: DetectionConfig, thresholds: tuple[float, ...],
                             argo_data_dir: str | Path | None) -> pd.DataFrame:
    """Use the same cleaned levels for vertical support and the density reference."""
    half = float(cfg.depth_interval)
    rows = []
    for year, year_anomalies in anomalies.groupby('Year', sort=True):
        profiles = load_argo_data(int(year), argo_data_dir,
                                  profile_ids=set(year_anomalies.Profile_number.astype(int)))
        grouped = profiles.groupby('Profile_number', sort=False)
        for anomaly in year_anomalies.itertuples(index=False):
            depth = float(anomaly.depth)
            record = {'Profile_number': int(anomaly.Profile_number), 'Year': int(year), 'peak_depth_m': depth,
                      'stored_delta_do': float(anomaly.delta_do)}
            profile, qc = _prepare_do_profile_for_detection(grouped.get_group(anomaly.Profile_number), cfg)
            if profile is None:
                rows.append({**record, 'status': qc['preprocess_reason']})
                continue
            z, o = profile['Depth'].to_numpy(float), profile['DO'].to_numpy(float)
            valid = np.isfinite(z) & np.isfinite(o)
            order = np.argsort(z[valid])
            z, o = z[valid][order], o[valid][order]
            window = (z >= depth - half) & (z <= depth + half)
            zw, ow = z[window], o[window]
            if len(zw) < 3 or np.isclose(zw[0], zw[-1]):
                rows.append({**record, 'status': 'window'})
                continue
            delta, _, _, upper, lower = _do_reference_delta(z, o, depth, half)
            reference = np.interp(zw, [upper, lower], [np.interp(upper, z, o), np.interp(lower, z, o)])
            excess = ow - reference
            peak = int(np.argmin(np.abs(zw - depth)))
            rows.append({
                **record, 'status': 'ok', 'recomputed_delta_do': delta,
                'delta_do_sigma0': _density_delta(profile, upper, depth, lower),
                'reproduced': bool(abs(delta - float(anomaly.delta_do)) <= 1e-4),
                'upper_endpoint_m': float(upper), 'lower_endpoint_m': float(lower),
                'endpoint_distance_above_m': depth - float(upper), 'endpoint_distance_below_m': float(lower) - depth,
                'window_levels': int(len(zw)),
                'levels_at_half_amplitude': _contiguous_levels(excess, peak, 0.5 * delta),
                **{f'levels_at_{_format_detection_value(float(t))}': _contiguous_levels(excess, peak, float(t))
                   for t in thresholds},
            })
    return pd.DataFrame(rows)


def calculate_argo_peak_robustness(
    matched_queue: str = 'primary_metadata_supported',
    thresholds: tuple[float, ...] = (20.0, 35.0, 50.0),
    argo_data_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    save_data: bool = True,
) -> dict:
    """Test support, endpoint placement and density references at the original strongest peak."""

    region_slug = _current_region_key()
    rob_cfg = _argo_peak_robustness_config()
    min_levels, min_distance = int(rob_cfg['min_support_levels']), float(rob_cfg['min_endpoint_distance_m'])
    tags = {float(t): _format_detection_value(t) for t in thresholds}
    base_cfg = DetectionConfig(do_threshold=min(tags))
    anomalies = pd.read_parquet(_peak_path(base_cfg, 2002, 2023, region_slug))
    support = _argo_peak_support_table(anomalies, base_cfg, tuple(tags), argo_data_dir)
    ok = support[support['status'].eq('ok')].set_index('Profile_number')
    layer = (float(base_cfg.anomaly_min_depth), float(base_cfg.anomaly_max_depth))
    rules = {
        'original': ('Original', None),
        'levels_at_threshold': (f'At least {min_levels} levels at the threshold',
                                lambda tag: ok[f'levels_at_{tag}'] >= min_levels),
        'levels_at_half_amplitude': (f'At least {min_levels} levels at half amplitude',
                                     lambda tag: ok['levels_at_half_amplitude'] >= min_levels),
        'endpoint_distance': (f'Endpoints at least {min_distance:g} m from the peak',
                              lambda tag: (ok['endpoint_distance_above_m'] >= min_distance)
                              & (ok['endpoint_distance_below_m'] >= min_distance)),
        'endpoints_in_layer': (f'Endpoints within {layer[0]:,.0f}–{layer[1]:,.0f} m',
                               lambda tag: (ok['upper_endpoint_m'] >= layer[0]) & (ok['lower_endpoint_m'] <= layer[1])),
    }

    occurrence = pd.read_parquet(base_cfg.output_dir('argo_do_occurrence', region_slug)
                                 / 'argo_do_occurrence_profiles.parquet')
    stored_bins = pd.read_parquet(base_cfg.output_dir('argo_do_occurrence_eke', region_slug)
                                  / 'argo_do_occurrence_eke_bins.parquet')
    edges = stored_bins.drop_duplicates('eke_bin').sort_values('eke_bin')
    bin_edges = np.r_[edges['eke_lower'].to_numpy(float), float(edges['eke_upper'].iloc[-1])]
    eke_euler = remap_glorys_eke_to_euler_grid(
        load_glorys_eke_native(glorys_processed_root / 'eke.zarr', include_count=False), grid_step_deg=1.0, method='linear')
    queue = pd.read_parquet(_scv_matched_queue_path(region_slug))
    is_ke = occurrence['is_ke'].astype(bool).to_numpy()

    summary_rows, matched_frames = [], []
    for variant, (label, rule) in rules.items():
        flags = {}
        for t, tag in tags.items():
            base = occurrence[f'has_delta_do_{tag}'].astype(bool).to_numpy()
            flags[t] = base
            if rule is not None:
                supported = rule(tag).reindex(occurrence.Profile_number, fill_value=False)
                flags[t] = base & supported.to_numpy(bool)
        variant_profiles = occurrence.assign(**{f'has_delta_do_{tags[t]}': flags[t] for t in tags})
        selected = variant_profiles.loc[variant_profiles.year.between(2002, 2022)]
        binned = build_do_threshold_eke_binned_summary(selected, eke_euler, tags, bin_edges)
        for t, tag in tags.items():
            positive = flags[t]
            bins = binned[binned['threshold_label'].eq(f'DO{tag}')].sort_values('eke_bin')
            summary_rows.append({
                'variant': variant, 'label': label, 'threshold_umol_kg': t, 'profiles': int(len(positive)),
                'anomaly_profiles': int(positive.sum()), 'occurrence_rate': float(positive.mean()),
                'ke_share': float(positive[is_ke].sum() / positive.sum()) if positive.any() else np.nan,
                'lowest_eke_bin_rate': float(bins['occurrence_rate'].iloc[0]),
                'highest_eke_bin_rate': float(bins['occurrence_rate'].iloc[-1]),
                'lowest_eke_bin_anomalies': int(bins['anomaly_numerator'].iloc[0]),
                'highest_eke_bin_anomalies': int(bins['anomaly_numerator'].iloc[-1]),
            })
        matched = queue.copy()
        for t, tag in tags.items():
            by_profile = pd.Series(flags[t], index=occurrence.Profile_number.to_numpy())
            matched[f'{variant}_has_delta_do_{tag}'] = by_profile.loc[queue.profile_number].to_numpy()
        effects = _summarize_scv_matched_queue(
            matched, matched_queue, scopes=('Global',), thresholds=tuple(tags), outcome=variant,
            outcome_prefix=f'{variant}_has_delta_do_', seed_outcome='profile')
        matched_frames.append(effects.assign(variant=variant, label=label))
    summary = pd.DataFrame(summary_rows)
    matched = pd.concat(matched_frames, ignore_index=True)

    density_rows = []
    for t in tags:
        details = support.loc[support.stored_delta_do >= t]
        valid = details.loc[details.reproduced & details.delta_do_sigma0.notna()]
        ratio = valid.delta_do_sigma0 / valid.recomputed_delta_do
        density_rows.append({
            'threshold_umol_kg': t, 'anomaly_profiles': int(len(details)), 'recomputed': int(len(valid)),
            'still_at_threshold': int(valid.delta_do_sigma0.ge(t).sum()),
            'median_amplitude_ratio': float(ratio.median()),
            'amplitude_ratio_p025': float(ratio.quantile(0.025)),
            'amplitude_ratio_p975': float(ratio.quantile(0.975)),
        })
    density = pd.DataFrame(density_rows)

    out_dir = (Path(output_dir) if output_dir is not None
               else base_cfg.output_dir('argo_peak_robustness', region_slug))
    if save_data:
        out_dir.mkdir(parents=True, exist_ok=True)
        support.to_parquet(out_dir / 'argo_peak_support.parquet', index=False)
        summary.to_parquet(out_dir / 'argo_peak_robustness_summary.parquet', index=False)
        matched.to_parquet(out_dir / 'argo_peak_robustness_matched.parquet', index=False)
        density.to_parquet(out_dir / 'argo_peak_robustness_density.parquet', index=False)
        print(f'[*] Peak robustness saved to {out_dir}')
    return {'support': support, 'summary': summary, 'matched': matched, 'density': density, 'output_dir': str(out_dir)}
