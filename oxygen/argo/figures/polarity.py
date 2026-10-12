"""META polarity and association-radius panels."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

from oxygen.argo.figures.journal import (
    _JOURNAL_COLORS,
    _draw_interval_beyond_axis,
    _journal_facet_axes,
    _journal_light_grid,
    _journal_log2_limits,
    _journal_log_axis,
    _journal_panel_grid,
    _journal_panel_label,
    _journal_radius_axes,
    _journal_rc,
    _journal_save,
    _journal_threshold_style,
    _journal_write_sources,
)
from oxygen.core.config import circle_enlargement_factor
from oxygen.core.detection import _format_detection_value, DetectionConfig
from oxygen.core.region import _current_region_key


_POLARITY_GROUP_STYLE = (('cyclonic', 'cyclone', 'Cyclonic eddies', 'v'), ('all', 'neutral', 'All surface eddies', 's'),
                         ('anticyclonic', 'anticyclone', 'Anticyclonic eddies', '^'), ('scv', 'scv', 'SCVs', 'o'))


def _draw_polarity_radius_panel(fig, relative: pd.DataFrame, threshold: float, scope: str, radius_factor: float,
                                limits: tuple[tuple[float, float], list[float]] | None = None,
                                title: str | None = None, legend: bool = True) -> None:
    colors = _JOURNAL_COLORS
    sub = relative[relative['threshold_umol_kg'].eq(float(threshold)) & relative['scope'].eq(scope)
                   & relative['group'].isin(['anticyclonic', 'cyclonic', 'all'])]
    (low, high), ticks = limits or _journal_log2_limits(sub[['ci_low', 'ci_high']].to_numpy())
    ax = _journal_radius_axes(fig, np.sort(sub['radius'].unique()), radius_factor, (low, high), ticks,
                              f'ΔDO{_format_detection_value(float(threshold))} observed/expected')
    for group, color_key, label, marker in _POLARITY_GROUP_STYLE[:3]:
        rows = sub[sub['group'].eq(group)].sort_values('radius')
        if group != 'all':
            ax.fill_between(rows['radius'], rows['ci_low'].clip(lower=low), rows['ci_high'].clip(upper=high),
                            color=colors[color_key], alpha=0.15, lw=0, zorder=2)
        ax.plot(rows['radius'], rows['observed_over_expected'], color=colors[color_key], lw=1.2, marker=marker, ms=3.8,
                mec='white', mew=0.4, zorder=3, label=label)
    if title:
        ax.set_title(title, fontsize=7, pad=3)
    if legend:
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], labels[::-1], loc='lower right', fontsize=6.4, handletextpad=0.3, labelspacing=0.3)


def _draw_all_eddies_radius_panel(fig, table: pd.DataFrame, radius_factor: float, title: str | None = None) -> None:
    (low, high), ticks = _journal_log2_limits(table[['ci_low', 'ci_high']].to_numpy())
    ax = _journal_radius_axes(fig, np.sort(table['radius'].unique()), radius_factor, (low, high), ticks,
                              'Observed/expected')
    for threshold in sorted(table['threshold_umol_kg'].unique()):
        color, marker = _journal_threshold_style(threshold)
        rows = table[table['threshold_umol_kg'].eq(threshold)].sort_values('radius')
        ax.fill_between(rows['radius'], rows['ci_low'].clip(lower=low), rows['ci_high'].clip(upper=high),
                        color=color, alpha=0.12, lw=0, zorder=2)
        ax.plot(rows['radius'], rows['observed_over_expected'], color=color, lw=1.2, marker=marker, ms=3.8,
                mec='white', mew=0.4, zorder=3, label=f'ΔDO{_format_detection_value(float(threshold))}')
    if title:
        ax.set_title(title, fontsize=7, pad=3)
    ax.legend(loc='lower right', fontsize=6.4, handletextpad=0.3, labelspacing=0.3)


def _draw_group_ratio_facets(fig, table: pd.DataFrame, scopes: list[str]) -> None:
    colors = _JOURNAL_COLORS
    thresholds = sorted(table['threshold_umol_kg'].unique())
    (low, high), ticks = _journal_log2_limits(table['observed_over_expected'].to_numpy())
    for k, (ax, scope) in enumerate(zip(_journal_facet_axes(fig, len(scopes), 0.5, 0.3), scopes)):
        ax.set_yscale('log')
        ax.set_ylim(low, high)
        _journal_log_axis(ax.yaxis, ticks)
        ax.axhline(1.0, color=colors['muted'], lw=0.7, zorder=1)
        for (group, color_key, _, marker), offset in zip(_POLARITY_GROUP_STYLE, (-0.27, -0.09, 0.09, 0.30)):
            rows = table[table['scope'].eq(scope) & table['group'].eq(group)].set_index('threshold_umol_kg')
            for j, row in enumerate(rows.loc[thresholds].itertuples()):
                x = j + offset
                _draw_interval_beyond_axis(ax, x, row.ci_low, row.ci_high, (low, high), colors[color_key])
                ax.plot(x, row.observed_over_expected, marker=marker, ls='none', ms=4.1 if group == 'scv' else 3.8,
                        mfc=colors[color_key], mec='white', mew=0.35, zorder=4)
                if row.ci_high > high:
                    ax.annotate(f'{row.observed_over_expected:.1f}', (x, row.observed_over_expected), xytext=(-5, 0),
                                textcoords='offset points', ha='right', va='center', fontsize=6.5, color=colors['ink'])
        ax.set_xticks(range(len(thresholds)), [f'ΔDO{_format_detection_value(float(t))}' for t in thresholds])
        ax.set_xlim(-0.48, len(thresholds) - 0.38)
        ax.tick_params(axis='x', length=0, pad=4)
        ax.set_title(scope, pad=4)
        _journal_light_grid(ax, 'y')
        if k == 0:
            ax.set_ylabel('Anomaly occurrence\n(× background)')


def _draw_matched_occurrence_facets(fig, rates: pd.DataFrame, scopes: list[tuple[str, str]]) -> None:
    colors = _JOURNAL_COLORS
    thresholds = sorted(rates['threshold_umol_kg'].unique())
    xs = np.arange(len(thresholds), dtype=float)
    top = 5 * np.ceil(100 * rates[['scv_rate', 'control_rate']].to_numpy(float).max() * 1.15 / 5)
    styles = (('scv_rate', -0.17, colors['scv'], colors['scv'], ''),
              ('control_rate', 0.17, colors['neutral'], colors['muted'], '//'))
    for k, (ax, (scope, title)) in enumerate(zip(_journal_facet_axes(fig, len(scopes), 0.52, 0.3), scopes)):
        sub = rates[rates['scope'].eq(scope)].set_index('threshold_umol_kg').loc[thresholds]
        for column, offset, face, edge, hatch in styles:
            values = 100 * sub[column].to_numpy(float)
            bars = ax.bar(xs + offset, values, width=0.30, color=face, edgecolor=edge, linewidth=0.45, hatch=hatch,
                          zorder=3)
            for bar, value in zip(bars, values):
                ax.annotate(f'{value:.1f}', (bar.get_x() + bar.get_width() / 2, value), xytext=(0, 2),
                            textcoords='offset points', ha='center', va='bottom', fontsize=6.5, color=colors['ink'])
        ax.set_xticks(xs, [f'ΔDO{_format_detection_value(float(t))}' for t in thresholds])
        ax.set_xlim(-0.6, len(thresholds) - 0.4)
        ax.set_ylim(0, top)
        ax.yaxis.set_major_locator(MultipleLocator(10))
        ax.tick_params(axis='x', length=0, pad=4)
        ax.set_title(title, pad=4)
        _journal_light_grid(ax, 'y')
        if k == 0:
            ax.set_ylabel('Anomaly occurrence (%)')


def plot_argo_do_meta_association_details(
    meta_radius_factor: float = circle_enlargement_factor,
    radial_threshold: float = 35.0,
    output_dir: str | Path | None = None,
    show_fig: bool = True,
    save_fig: bool = True,
    save_data: bool = True,
) -> dict:
    """Compare occurrence by polarity and distance in effective radii."""

    region_slug = _current_region_key()
    cfg = DetectionConfig()
    relative = pd.read_parquet(cfg.output_dir('argo_do_occurrence_by_polarity', region_slug)
                               / 'argo_do_polarity_relative_occurrence.parquet')
    polarity = relative[relative['threshold_umol_kg'].eq(float(radial_threshold)) & relative['group'].ne('scv')
                        & relative['scope'].isin(['Global', 'KE', 'Outside KE'])]
    all_eddies = relative[relative['scope'].eq('Global') & relative['group'].eq('all')]

    with plt.rc_context(_journal_rc()):
        fig, cells = _journal_panel_grid([(2.6, 2), (2.6, 2)])
        limits = _journal_log2_limits(polarity[['ci_low', 'ci_high']].to_numpy())
        for cell, scope, legend in ((cells[0], 'Global', True), (cells[2], 'KE', False),
                                    (cells[3], 'Outside KE', False)):
            _draw_polarity_radius_panel(cell, polarity, radial_threshold, scope, meta_radius_factor, limits,
                                        title=scope, legend=legend)
        _draw_all_eddies_radius_panel(cells[1], all_eddies, meta_radius_factor, title='All surface eddies')
        for cell, label in zip(cells, 'abcd'):
            _journal_panel_label(cell, f'({label})')
        out_dir = Path(output_dir) if output_dir is not None else cfg.output_dir(
            'plot_argo_do_meta_association_details', region_slug
        )
        figure_path = _journal_save(fig, out_dir, 'argo_do_meta_association_details', show_fig, save_fig)

    sources = {'polarity_radius': polarity, 'all_eddies_radius': all_eddies}
    if save_data:
        _journal_write_sources(out_dir, sources)
    return {'sources': sources, 'figure_path': figure_path, 'output_dir': str(out_dir)}
