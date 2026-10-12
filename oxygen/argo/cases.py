"""Inspect an individual peak and sample profiles on common density surfaces."""

import numpy as np
import pandas as pd
from pathlib import Path

from oxygen.argo.argo_io import load_argo_data
from oxygen.core.detection import (
    _do_reference_delta,
    _prepare_do_profile_for_detection,
    calculate_delta_do,
    DetectionConfig,
)
from oxygen.core.region import _current_region_key


def describe_delta_do_construction(
    profile_number: int,
    year: int,
    threshold: float = 20.0,
    output_dir: str | Path | None = None,
    save_data: bool = True,
) -> dict:
    """Export native levels and reference minima for the example profile."""

    cfg = DetectionConfig(do_threshold=float(threshold))
    raw = load_argo_data(int(year), profile_ids={int(profile_number)})
    if raw.empty:
        raise ValueError(f'Profile {profile_number} is not in the {year} Argo parquet.')
    clean, _ = _prepare_do_profile_for_detection(raw, cfg)
    if clean is None:
        raise ValueError(f'Profile {profile_number} does not pass the DO detector preprocessing.')
    candidates = calculate_delta_do(raw, detection_config=cfg)
    in_layer = (candidates['depth'].between(cfg.anomaly_min_depth, cfg.anomaly_max_depth)
                if not candidates.empty else pd.Series(dtype=bool))
    if not in_layer.any():
        raise ValueError(f'Profile {profile_number} has no ΔDO peak of at least {threshold:g} in the search layer.')
    peak_depth = float(candidates[in_layer].nlargest(1, 'delta_do')['depth'].iloc[0])

    depth = clean['Depth'].to_numpy(float)
    oxygen = clean['DO'].to_numpy(float)
    half = float(cfg.depth_interval)
    delta, observed, reference, upper, lower = _do_reference_delta(depth, oxygen, peak_depth, half)
    window = np.isfinite(oxygen) & (depth >= max(0.0, peak_depth - half)) & (depth <= peak_depth + half)
    levels = pd.DataFrame({
        'depth_m': depth,
        'do_umol_kg': oxygen,
        'in_reference_window': window,
        'in_search_layer': (depth >= cfg.anomaly_min_depth) & (depth <= cfg.anomaly_max_depth),
    })
    meta = raw.iloc[0]
    construction = pd.DataFrame([{
        'profile_number': int(profile_number),
        'platform_number': int(meta['Platform_number']),
        'date': pd.Timestamp(int(meta['Year']), int(meta['Month']), int(meta['Day'])),
        'lon': float(meta['Longitude']),
        'lat': float(meta['Latitude']),
        'threshold_umol_kg': float(threshold),
        'peak_depth_m': peak_depth,
        'peak_do': observed,
        'reference_do_at_peak': reference,
        'delta_do': delta,
        'upper_endpoint_depth_m': upper,
        'upper_endpoint_do': float(np.interp(upper, depth, oxygen)),
        'lower_endpoint_depth_m': lower,
        'lower_endpoint_do': float(np.interp(lower, depth, oxygen)),
        'half_window_m': half,
        'search_layer_top_m': float(cfg.anomaly_min_depth),
        'search_layer_bottom_m': float(cfg.anomaly_max_depth),
    }])

    out_dir = (Path(output_dir) if output_dir is not None
               else cfg.output_dir('delta_do_construction', _current_region_key()))
    if save_data:
        out_dir.mkdir(parents=True, exist_ok=True)
        levels.to_parquet(out_dir / f'delta_do_construction_{int(profile_number)}_levels.parquet', index=False)
        construction.to_parquet(out_dir / f'delta_do_construction_{int(profile_number)}.parquet', index=False)
        print(f'[*] ΔDO construction for profile {int(profile_number)} saved to {out_dir}')
    return {'levels': levels, 'construction': construction, 'output_dir': str(out_dir)}


def _profile_value_on_isopycnal(sigma0: np.ndarray, values: np.ndarray, target: float) -> float:
    """Interpolate a value where the profile crosses the target density."""
    envelope = np.maximum.accumulate(np.asarray(sigma0, dtype=float))
    if not (envelope.min() <= target <= envelope.max()):
        return np.nan
    keep = np.r_[True, np.diff(envelope) > 0]
    return float(np.interp(target, envelope[keep], np.asarray(values, dtype=float)[keep]))
