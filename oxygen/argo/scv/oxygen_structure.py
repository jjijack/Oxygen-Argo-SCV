"""Profile-based oxygen structure of SCV cores."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from oxygen.argo.scv.effects import _scv_queue_profile_columns
from oxygen.argo.scv.identity import _scv_anchor_lens_records
from oxygen.core.config import _PROC_CFG, _scv_matched_control_config
from oxygen.core.detection import DetectionConfig
from oxygen.core.region import _current_region_key


def _scv_core_oxygen_structure_config() -> dict:
    return _PROC_CFG['processing']['scv_core_oxygen_structure']


def _core_oxygen_bump(depth: np.ndarray, oxygen: np.ndarray, core_depth: float, near_m: float, window_m: float,
                      layer: tuple[float, float]) -> tuple[float, float]:
    best_depth, best_drop = np.nan, np.nan
    for i in find_peaks(oxygen)[0]:
        z = depth[i]
        if not layer[0] <= z <= layer[1] or abs(z - core_depth) > near_m:
            continue
        above = (depth < z) & (depth >= z - window_m)
        below = (depth > z) & (depth <= z + window_m)
        if not above.any() or not below.any():
            continue
        drop = min(oxygen[i] - oxygen[above].min(), oxygen[i] - oxygen[below].min())
        if np.isnan(best_drop) or drop > best_drop:
            best_depth, best_drop = float(z), float(drop)
    return best_depth, best_drop


def calculate_scv_core_oxygen_structure(
    argo_data_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    save_data: bool = True,
) -> dict:
    """Measure oxygen and local prominence separately at the hydrographic core."""

    st_cfg = _scv_core_oxygen_structure_config()
    low_fraction, rich_min = float(st_cfg['low_core_fraction']), float(st_cfg['rich_min_core_oxygen'])
    window, min_drop = float(st_cfg['bump_drop_window_m']), float(st_cfg['bump_min_drop'])
    reference_half_window = float(st_cfg['reference_half_window_m'])
    near = float(_scv_matched_control_config()['core_anomaly_tolerance_m'])
    region_slug = _current_region_key()
    cfg = DetectionConfig()
    layer = (float(cfg.anomaly_min_depth), float(cfg.anomaly_max_depth))

    profiles = pd.read_parquet(cfg.output_dir('argo_do_occurrence', region_slug) / 'argo_do_occurrence_profiles.parquet')
    scv = profiles.loc[profiles['scv_associated'].astype(bool)].rename(columns={'Profile_number': 'profile_number'})
    lens = _scv_anchor_lens_records(scv['profile_number'].astype(int)).set_index('anchor_profile_number')
    columns = _scv_queue_profile_columns(scv[['profile_number', 'year']], argo_data_dir, support='oxygen')
    rows = []
    for profile in scv.itertuples():
        pn = int(profile.profile_number)
        record, col = lens.loc[pn], columns[pn]
        core = float(record['core_depth_m'])
        core_oxygen = float(np.interp(core, col['depth'], col['do'], left=np.nan, right=np.nan))
        window_depths = col['depth'][np.abs(col['depth'] - core) <= reference_half_window]
        upper = window_depths[0] if len(window_depths) and window_depths[0] < core else np.nan
        lower = window_depths[-1] if len(window_depths) and window_depths[-1] > core else np.nan
        upper_o2 = float(np.interp(upper, col['depth'], col['do']))
        lower_o2 = float(np.interp(lower, col['depth'], col['do']))
        if upper < core < lower:
            reference = float(np.interp(core, [upper, lower], [upper_o2, lower_o2]))
            reference_status = 'bracketed'
        else:
            reference = np.nan
            reference_status = 'insufficient_window_observations' if len(window_depths) < 2 else 'core_not_bracketed'
        contrast = core_oxygen - reference
        bump_depth, bump_drop = _core_oxygen_bump(col['depth'], col['do'], core, near, window, layer)
        kind = {'M': 'minty', 'S': 'spicy'}[record['mccoy_scv_type']]
        structure = None
        if kind == 'spicy':
            structure = 'other'
            if not np.isfinite(contrast):
                structure = 'unassessable'
            elif core_oxygen < low_fraction * reference:
                structure = 'low_o2_core'
            elif contrast > 0 and core_oxygen >= rich_min and bump_drop >= min_drop:
                structure = 'o2_rich_core'
        rows.append({'profile_number': pn, 'platform_number': int(profile.platform_number), 'type': kind,
                     'lon': float(profile.lon), 'lat': float(profile.lat), 'core_depth_m': core,
                     'core_oxygen': core_oxygen, 'core_reference_oxygen': reference,
                     'core_reference_fraction': core_oxygen / reference if reference > 0 else np.nan,
                     'bump_depth_m': bump_depth, 'bump_drop': bump_drop, 'oxygen_structure': structure,
                     'core_reference_method': 'core_centered_outermost_observations',
                     'core_reference_half_window_m': reference_half_window,
                     'core_reference_upper_depth_m': upper, 'core_reference_lower_depth_m': lower,
                     'core_reference_upper_oxygen': upper_o2, 'core_reference_lower_oxygen': lower_o2,
                     'core_reference_contrast': contrast, 'core_reference_status': reference_status})
    structure = pd.DataFrame(rows)

    out_dir = (Path(output_dir) if output_dir is not None
               else cfg.output_dir('scv_core_oxygen_structure', region_slug))
    if save_data:
        out_dir.mkdir(parents=True, exist_ok=True)
        structure.to_parquet(out_dir / 'scv_core_oxygen_structure.parquet', index=False)
        print(f'[*] SCV core oxygen structure saved to {out_dir}')
    return {'structure': structure, 'output_dir': str(out_dir)}
