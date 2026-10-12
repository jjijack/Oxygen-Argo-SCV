"""Local EKE distributions, regional comparisons and sensitivity panels."""


import numpy as np
import pandas as pd

from oxygen.argo.figures.journal import (
    _JOURNAL_COLORS,
    _journal_light_grid,
    _journal_threshold_style,
    _journal_write_sources,
)
from oxygen.argo.local_eke import (
    _LOCAL_EKE_REGION_GROUPS,
    _argo_local_eke_config,
    _argo_local_eke_profiles,
    _cell_season_strata,
    _local_eke_elevated,
)
from oxygen.core.detection import _format_detection_value, DetectionConfig
from oxygen.core.region import _current_region_key


_LOCAL_EKE_GROUP_LABELS = {
    'Global': 'Global', 'KE': 'KE', 'Outside KE': 'Outside KE', 'Pacific excluding KE': 'Pacific\n(excl. KE)',
    'Southern Ocean': 'Southern\nOcean', 'Atlantic': 'Atlantic', 'Indian': 'Indian',
}


def _draw_local_eke_relative_panel(ax, effects: pd.DataFrame, groups: list[str],
                                   thresholds: tuple[float, ...] = (20.0, 35.0, 50.0),
                                   variant: str = 'main') -> None:
    rows = effects[effects['variant'] == variant]
    width = 0.8 / len(thresholds)
    ink = _JOURNAL_COLORS['ink']
    for group_index, group in enumerate(groups):
        for threshold_index, threshold in enumerate(thresholds):
            row = rows[(rows['group'] == group) & (rows['threshold_umol_kg'] == float(threshold))].iloc[0]
            color, _ = _journal_threshold_style(threshold)
            x = group_index + (threshold_index - (len(thresholds) - 1) / 2) * width
            value = row['relative_increase_pct']
            label = f'ΔDO{_format_detection_value(float(threshold))}' if group_index == 0 else None
            if row['matched_positive_floats'] < 2:
                continue
            ax.bar(x, value, width * 0.88, color=color, zorder=2, label=label)
            ax.errorbar(x, value, yerr=[[value - row['relative_increase_ci_low']],
                                        [row['relative_increase_ci_high'] - value]],
                        color=ink, lw=0.6, capsize=1.6, capthick=0.6, zorder=3)
    ax.axhline(0, color=ink, lw=0.6, zorder=2)
    ax.set_xticks(range(len(groups)), [_LOCAL_EKE_GROUP_LABELS.get(group, group) for group in groups])
    ax.tick_params(axis='x', length=0)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylabel('Relative increase in\nelevated-EKE frequency (%)')
    _journal_light_grid(ax, 'y')


def _draw_local_eke_distribution(ax, centers: np.ndarray, density_positive, density_negative) -> None:
    colors = _JOURNAL_COLORS
    observed_color, _ = _journal_threshold_style(35.0)
    ax.fill_between(centers, density_negative, step='mid', color=colors['light'], lw=0, zorder=1,
                    label='Without a ΔDO35 anomaly,\nsame cells and seasons')
    ax.step(centers, density_positive, where='mid', color=observed_color, lw=1.1, zorder=3,
            label='With a ΔDO35 anomaly')
    ax.axvline(0, color=colors['ink'], lw=0.6, zorder=2)


def export_argo_local_eke_sources() -> None:
    """Export local EKE comparisons and profile-level distributions."""
    cfg = _argo_local_eke_config()
    cell_deg = float(cfg['stratum_cell_deg'])
    years = (int(cfg['reference_years'][0]), int(cfg['reference_years'][1]))
    t0 = np.datetime64(f'{years[0]}-01-01', 'D')
    region_slug = _current_region_key()
    cfg_do = DetectionConfig()
    local_dir = cfg_do.output_dir('argo_local_eke', region_slug)
    local = pd.read_parquet(local_dir / 'argo_local_eke_profiles.parquet')
    effects = pd.read_parquet(local_dir / 'argo_local_eke_effects.parquet')
    profiles = _argo_local_eke_profiles(t0, np.datetime64(f'{years[1]}-12-31', 'D'))
    frame = profiles.merge(local, on='Profile_number', how='inner', validate='one_to_one')

    kept, _ = _local_eke_elevated(frame, 'box', 'same_window', cell_deg)
    positive = kept['has_delta_do_35'].astype(bool).to_numpy()
    strata = pd.factorize(_cell_season_strata(kept, cell_deg))[0]
    n_strata = int(strata.max()) + 1
    pos_strata = np.bincount(strata, positive.astype(float), n_strata)
    neg_strata = np.bincount(strata, (~positive).astype(float), n_strata)
    both = (pos_strata > 0) & (neg_strata > 0)
    with np.errstate(invalid='ignore', divide='ignore'):
        negative_weight = np.where(both, pos_strata / neg_strata, 0.0)[strata]
    log_ratio = np.log2(kept['r_same_window_box'].to_numpy())
    edges = np.linspace(-3.0, 3.0, 41)
    clipped = np.clip(log_ratio, edges[0] + 1e-9, edges[-1] - 1e-9)
    in_both = both[strata]
    density_positive, _ = np.histogram(clipped[positive & in_both], bins=edges, density=True)
    density_negative, _ = np.histogram(clipped[~positive & in_both], bins=edges, density=True,
                                       weights=negative_weight[~positive & in_both])
    distribution = pd.DataFrame({'log2_ratio_low': edges[:-1], 'log2_ratio_high': edges[1:],
                                 'density_delta_do35': density_positive, 'density_matched_other': density_negative})

    scopes = ['Global', 'KE', 'Outside KE']
    groups = [*scopes, *_LOCAL_EKE_REGION_GROUPS]
    main = effects.loc[effects['variant'].eq('main') & effects['group'].isin(groups)]
    sensitivity = effects.loc[effects['group'].isin(scopes) & effects['threshold_umol_kg'].eq(35)]

    sources = {'ratio_distribution': distribution, 'local_eke_effects': main, 'eke_sensitivity': sensitivity}
    _journal_write_sources(cfg_do.output_dir('plot_argo_local_eke_association', region_slug), sources)
