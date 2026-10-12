"""Detect oxygen maxima at native sampling levels."""

from scipy.signal import find_peaks
import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from typing import Any

from oxygen.core.config import _PROC_CFG, plots_output_root
from oxygen.core.region import _current_region_key

_settings = _PROC_CFG['processing']
_cleaning = _settings['argo_do_cleaning']
_ARGO_DO_EXCLUDED_PLATFORMS = frozenset(_cleaning['excluded_platforms'])
_ARGO_DO_EXCLUDED_PROFILES = frozenset(_cleaning['excluded_profiles'])
_ARGO_DO_COLLISION_CFG = _cleaning['collision']
_ARGO_DO_SPIKE_CFG = _cleaning['spike']


def _format_detection_value(value) -> str:
    return f"{float(value):g}".replace('.', 'p').replace('-', 'n')


@dataclass(kw_only=True)
class DetectionConfig:
    """Native-level peak criteria and output naming."""

    do_threshold: float = _settings['default_delta_do_threshold']

    depth_interval: float = _settings['depth_interval']
    anomaly_min_depth: float = _settings['anomaly_min_depth']
    anomaly_max_depth: float = _settings['anomaly_max_depth']
    depth_merge_tolerance: float = _settings['depth_merge_tolerance']
    argo_do_cleaning: bool = True

    def file_stem(self) -> str:
        core = f"do{_format_detection_value(self.do_threshold)}"
        depth = ''
        if self.anomaly_min_depth is not None and float(self.anomaly_min_depth) > 0:
            depth = f"_depth{_format_detection_value(self.anomaly_min_depth)}m"
        return f"{core}{depth}"

    def output_dir(self, fn_name: str, region_slug: str | None = None, plots_root: str | Path | None = None) -> Path:
        slug = region_slug or _current_region_key()
        base = Path(plots_root) if plots_root is not None else Path(plots_output_root)
        return base / 'do' / slug / fn_name


def _argo_do_collision_bands(
    depth: np.ndarray,
    temperature: np.ndarray,
    oxygen: np.ndarray,
) -> tuple[list[tuple[float, float]], int]:
    """Locate spuriously interleaved levels using the configured spacing and property tests."""

    cfg = _ARGO_DO_COLLISION_CFG
    if depth.size < cfg['min_levels']:
        return [], 0
    step = np.diff(depth)
    neighbor_step = np.minimum(np.r_[np.inf, step[:-1]], np.r_[step[1:], np.inf])
    pair = np.flatnonzero((step < cfg['pair_max_dz_m']) & (step < cfg['pair_relative_dz'] * neighbor_step))
    if pair.size == 0:
        return [], 0
    center = 0.5 * (depth[pair] + depth[pair + 1])
    spacing = depth[pair + 1] - depth[pair]

    z = depth - depth.mean()
    zc = center - depth.mean()
    lo = np.searchsorted(z, zc - cfg['fit_half_window_m'], 'left')
    hi = np.searchsorted(z, zc + cfg['fit_half_window_m'], 'right')
    count = (hi - lo - 2).astype(float)

    def windowed_slope(values: np.ndarray) -> np.ndarray:
        sums = {}
        for name, series in (('z', z), ('v', values), ('zz', z * z), ('zv', z * values)):
            cumulative = np.concatenate([[0.0], np.cumsum(series)])

            sums[name] = cumulative[hi] - cumulative[lo] - series[pair] - series[pair + 1]
        with np.errstate(invalid='ignore', divide='ignore'):
            return (count * sums['zv'] - sums['z'] * sums['v']) / (count * sums['zz'] - sums['z'] ** 2)

    hit = np.zeros(pair.size, dtype=bool)
    for values, noise in ((temperature, cfg['temperature_noise']), (oxygen, cfg['do_noise'])):
        ratio = np.abs(values[pair + 1] - values[pair]) / (np.abs(windowed_slope(values)) * spacing + noise)
        hit |= ratio > cfg['ratio_threshold']
    hit &= count >= cfg['fit_min_levels']
    n_hit = int(hit.sum())
    if n_hit < cfg['min_pairs']:
        return [], n_hit
    hit_center = np.sort(center[hit])
    breaks = np.flatnonzero(np.diff(hit_center) > cfg['link_m'])
    tops = np.r_[hit_center[0], hit_center[breaks + 1]]
    bottoms = np.r_[hit_center[breaks], hit_center[-1]]
    return [(float(top) - cfg['pad_m'], float(bottom) + cfg['pad_m']) for top, bottom in zip(tops, bottoms)], n_hit


def _argo_do_spike_mask(
    depth: np.ndarray,
    oxygen: np.ndarray,
    temperature: np.ndarray,
    salinity: np.ndarray,
) -> np.ndarray:
    """Flag isolated spikes relative to adjacent observations."""

    cfg = _ARGO_DO_SPIKE_CFG
    n = depth.size
    spike = np.zeros(n, dtype=bool)
    if n < 4:
        return spike
    mid = 0.5 * (depth[:-1] + depth[1:])
    scale_lo = np.searchsorted(mid, depth - cfg['scale_half_window_m'], 'left')
    scale_hi = np.searchsorted(mid, depth + cfg['scale_half_window_m'], 'right')
    steps = {
        'do': np.abs(np.diff(oxygen)),
        'temperature': np.abs(np.diff(temperature)),
        'salinity': np.abs(np.diff(salinity)),
    }

    def local_scale(name: str, levels: np.ndarray) -> float:
        scales = [
            np.median(steps[name][scale_lo[j]:scale_hi[j]]) * 1.4826
            for j in levels if scale_hi[j] > scale_lo[j]
        ]
        return float(np.mean(scales)) if scales else np.nan

    for width in range(1, int(cfg['max_levels']) + 1):
        start = np.arange(1, n - width)
        if start.size == 0:
            continue
        upper, lower = start - 1, start + width
        span = depth[lower] - depth[upper]
        surrounding = np.maximum.reduce([
            np.abs(oxygen[lower] - oxygen[upper]),
            np.where(upper >= 1, steps['do'][np.maximum(upper - 1, 0)], 0.0),
            np.where(lower <= n - 2, steps['do'][np.minimum(lower, n - 2)], 0.0),
        ])
        run = start[:, None] + np.arange(width)[None, :]
        with np.errstate(invalid='ignore', divide='ignore'):
            frac = (depth[run] - depth[upper][:, None]) / span[:, None]

        def deviation(values: np.ndarray) -> np.ndarray:
            return values[run] - (values[upper][:, None] + (values[lower] - values[upper])[:, None] * frac)

        do_dev = deviation(oxygen)
        mean_dev = np.abs(do_dev.mean(axis=1))
        candidate = (
            (span > 0) & (span <= cfg['max_span_m'])
            & (np.all(do_dev > 0, axis=1) | np.all(do_dev < 0, axis=1))
            & (mean_dev > cfg['neighbor_ratio'] * surrounding)
            & (mean_dev > cfg['do_k'] * cfg['do_floor'])
        )
        if not candidate.any():
            continue
        temperature_dev = np.abs(deviation(temperature)).max(axis=1)
        salinity_dev = np.abs(deviation(salinity)).max(axis=1)
        for c in np.flatnonzero(candidate):
            levels = run[c]
            if spike[upper[c]] or spike[lower[c]] or spike[levels].any():
                continue
            if mean_dev[c] <= cfg['do_k'] * np.fmax(local_scale('do', levels), cfg['do_floor']):
                continue
            if temperature_dev[c] > cfg['temperature_k'] * np.fmax(
                local_scale('temperature', levels), cfg['temperature_floor']
            ):
                continue
            if salinity_dev[c] > cfg['salinity_k'] * np.fmax(
                local_scale('salinity', levels), cfg['salinity_floor']
            ):
                continue
            spike[levels] = True
    return spike


def _argo_do_source_excluded(profile: pd.DataFrame, do_col: str) -> bool:
    if f'{do_col}_Flag' not in profile.columns:
        return False
    for column, excluded in (
        ('Platform_number', _ARGO_DO_EXCLUDED_PLATFORMS),
        ('Profile_number', _ARGO_DO_EXCLUDED_PROFILES),
    ):
        if not excluded:
            continue
        if column not in profile.columns:
            raise ValueError(f'Argo DO exclusion needs the {column} column.')
        values = pd.to_numeric(profile[column], errors='coerce').dropna()
        if not values.empty and int(values.iloc[0]) in excluded:
            return True
    return False


def _prepare_do_profile_for_detection(
    profile_data: pd.DataFrame,
    detection_config: DetectionConfig,
    *,
    depth_col: str = 'Depth',
    do_col: str = 'DO',
    salinity_col: str = 'Salinity',
    temperature_col: str = 'Temperature',
    remove_outliers: bool = True,
    oxygen_only: bool = False,
) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    """Apply the shared observation and level checks, then sort distinct depths."""

    work = profile_data.copy()
    diagnostics: dict[str, Any] = {
        'raw_rows': int(len(work)),
        'collision_pairs': 0,
        'collision_levels': 0,
        'spike_levels': 0,
        'clean_rows_before_depth_dedup': 0,
        'clean_rows_after_depth_dedup': 0,
        'duplicate_depth_groups': 0,
        'duplicate_depth_rows_removed': 0,
        'detector_preprocessed': False,
        'preprocess_reason': 'profile_not_returned',
    }
    for column in [depth_col, do_col, salinity_col, temperature_col]:
        if column in work.columns:
            work[column] = pd.to_numeric(work[column], errors='coerce')

    if remove_outliers and _argo_do_source_excluded(work, do_col):
        diagnostics['preprocess_reason'] = 'excluded_do_source'
        return None, diagnostics

    drop_subset = [depth_col, do_col, salinity_col, temperature_col]
    cleaning = bool(remove_outliers and detection_config.argo_do_cleaning) and all(
        column in work.columns for column in drop_subset
    )
    if remove_outliers:
        good_qc_flags = ['1', '2', '5', '8', 1, 2, 5, 8]
        bands: list[tuple[float, float]] = []
        if cleaning:
            evidence = work[[depth_col, temperature_col, do_col]]
            do_qc_column = f'{do_col}_Flag'
            if do_qc_column in work.columns:
                evidence = evidence.loc[work[do_qc_column].isin(good_qc_flags)]
            evidence = evidence.dropna().sort_values(depth_col, kind='mergesort')
            bands, diagnostics['collision_pairs'] = _argo_do_collision_bands(
                evidence[depth_col].to_numpy(dtype=float),
                evidence[temperature_col].to_numpy(dtype=float),
                evidence[do_col].to_numpy(dtype=float),
            )
        for variable in [do_col, salinity_col, temperature_col]:
            qc_column = f'{variable}_Flag'
            if qc_column in work.columns:
                bad_qc = ~work[qc_column].isin(good_qc_flags)
                work.loc[bad_qc, variable] = np.nan
        if bands:
            depth_values = work[depth_col].to_numpy(dtype=float)
            in_band = np.zeros(len(work), dtype=bool)
            for top, bottom in bands:
                in_band |= (depth_values >= top) & (depth_values <= bottom)
            diagnostics['collision_levels'] = int(
                (in_band & work[drop_subset].notna().all(axis=1).to_numpy()).sum()
            )
            work.loc[in_band, do_col] = np.nan

    cleaned = work.dropna(subset=drop_subset).copy()
    if cleaning and len(cleaned) >= 4:
        cleaned = cleaned.sort_values(depth_col, kind='mergesort')
        spike = _argo_do_spike_mask(
            cleaned[depth_col].to_numpy(dtype=float),
            cleaned[do_col].to_numpy(dtype=float),
            cleaned[temperature_col].to_numpy(dtype=float),
            cleaned[salinity_col].to_numpy(dtype=float),
        )
        diagnostics['spike_levels'] = int(spike.sum())
        cleaned = cleaned.loc[~spike]
    if oxygen_only:
        # Levels missing temperature or salinity could not enter the joint spike test.
        extra = work.loc[work[[temperature_col, salinity_col]].isna().any(axis=1)].dropna(subset=[depth_col, do_col])
        cleaned = pd.concat([cleaned, extra], ignore_index=True)
    diagnostics['clean_rows_before_depth_dedup'] = int(len(cleaned))
    if len(cleaned) < 5:
        diagnostics['preprocess_reason'] = 'clean_rows_before_depth_dedup_below_five'
        return None, diagnostics

    # Prefer measured levels (QC 1 or 2), then corrected (5) and interpolated (8).
    # A stable sort preserves the first observation on ties.
    duplicates = cleaned[depth_col].duplicated(keep=False)
    if duplicates.any():
        diagnostics['duplicate_depth_groups'] = int(cleaned.loc[duplicates, depth_col].nunique())
        qc_column = f'{do_col}_Flag'
        if qc_column in cleaned:
            priority = {1: 0, 2: 1, 5: 2, 8: 3}
            rank = pd.to_numeric(cleaned[qc_column], errors='coerce').map(priority)
            cleaned = cleaned.iloc[rank.fillna(4).to_numpy().argsort(kind='stable')]
        cleaned = cleaned.drop_duplicates(depth_col, keep='first')
        diagnostics['duplicate_depth_rows_removed'] = diagnostics['clean_rows_before_depth_dedup'] - len(cleaned)

    cleaned = cleaned.sort_values(depth_col).reset_index(drop=True)
    diagnostics['clean_rows_after_depth_dedup'] = len(cleaned)
    if len(cleaned) < 5:
        diagnostics['preprocess_reason'] = 'clean_rows_after_depth_dedup_below_five'
        return None, diagnostics
    diagnostics['detector_preprocessed'] = True
    diagnostics['preprocess_reason'] = 'preprocessing_passed'
    return cleaned, diagnostics


def _do_reference_delta(
    depth_values: np.ndarray,
    values: np.ndarray,
    target_depth: float,
    half_window: float,
) -> tuple[float, float, float, float, float]:
    """Interpolate between the oxygen minima on either side of the target within the depth window."""
    z, o = np.asarray(depth_values, float), np.asarray(values, float)
    valid = np.isfinite(z) & np.isfinite(o)
    order = np.argsort(z[valid], kind='stable')
    z, o = z[valid][order], o[valid][order]
    up = np.flatnonzero((z >= target_depth - half_window) & (z <= target_depth))
    lo = np.flatnonzero((z >= target_depth) & (z <= target_depth + half_window))
    if not len(up) or not len(lo):
        return (np.nan,) * 5
    a, b = up[np.argmin(o[up])], lo[np.argmin(o[lo])]
    if np.isclose(z[a], z[b]):
        return (np.nan,) * 5
    observed = float(np.interp(target_depth, z, o))
    reference = float(np.interp(target_depth, [z[a], z[b]], [o[a], o[b]]))
    return observed - reference, observed, reference, float(z[a]), float(z[b])


def _do_native_peak_candidates(depth_values: np.ndarray, do_values: np.ndarray,
                               cfg: DetectionConfig) -> list[dict]:
    """Test unsmoothed local maxima. For a plateau use the middle sample rounded down."""
    candidates = []
    for index in find_peaks(do_values)[0]:
        depth = float(depth_values[index])
        if cfg.anomaly_min_depth is not None and depth < cfg.anomaly_min_depth:
            continue
        if cfg.anomaly_max_depth is not None and cfg.anomaly_max_depth > 0 and depth > cfg.anomaly_max_depth:
            continue
        delta, observed, reference, upper, lower = _do_reference_delta(
            depth_values, do_values, depth, float(cfg.depth_interval))
        if np.isfinite(delta) and delta >= cfg.do_threshold:
            candidates.append({'depth': depth, 'delta_do': delta, 'do_value': observed,
                               'reference_do': reference, 'upper_endpoint_depth_m': upper,
                               'lower_endpoint_depth_m': lower})
    return candidates


def calculate_delta_do(data, detection_config=None):
    """Return native peaks after quality control, retaining the strongest of close neighbors."""
    cfg = detection_config if detection_config is not None else DetectionConfig()
    records = []
    for number, cast in data.groupby('Profile_number'):
        clean, _ = _prepare_do_profile_for_detection(cast, cfg)
        if clean is None:
            continue
        peaks = _do_native_peak_candidates(clean.Depth.to_numpy(float), clean.DO.to_numpy(float), cfg)
        kept = []
        for peak in sorted(peaks, key=lambda row: row['delta_do'], reverse=True):
            if all(abs(peak['depth'] - z) >= cfg.depth_merge_tolerance for z in kept):
                records.append({'Profile_number': number, **peak})
                kept.append(peak['depth'])
    return pd.DataFrame(records)
