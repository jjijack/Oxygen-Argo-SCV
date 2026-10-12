"""Oxygen peak occurrence by region and eddy setting."""

from pathlib import Path

import cartopy.crs as ccrs
from matplotlib.colors import LinearSegmentedColormap, LogNorm, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

from oxygen.argo.euler import _build_euler_grid_edges, _profile_counts
from oxygen.argo.figures.journal import (
    _JOURNAL_COLORS,
    _JOURNAL_FULL_WIDTH_IN,
    _JOURNAL_UNIT,
    _box_outline,
    _grid_to_lon360,
    _inch_axes,
    _inch_point,
    _inch_rect,
    _inch_size,
    _journal_add_land,
    _journal_eke_hatch,
    _journal_eke_hatch_legend,
    _journal_light_grid,
    _journal_map_axes,
    _journal_occurrence_colorbar,
    _journal_occurrence_handles,
    _journal_occurrence_mesh,
    _journal_panel_grid,
    _journal_panel_label,
    _journal_rc,
    _journal_save,
    _journal_threshold_style,
    _journal_write_sources,
)
from oxygen.argo.figures.local_eke import _draw_local_eke_distribution, _draw_local_eke_relative_panel
from oxygen.argo.figures.polarity import (
    _POLARITY_GROUP_STYLE,
    _draw_group_ratio_facets,
    _draw_matched_occurrence_facets,
)
from oxygen.argo.glorys import load_glorys_eke_native, remap_glorys_eke_to_euler_grid
from oxygen.argo.local_eke import _LOCAL_EKE_REGION_GROUPS
from oxygen.argo.occurrence import _ARGO_OCCURRENCE_REGIONS
from oxygen.argo.scv.effects import _scv_matched_effects_path
from oxygen.core.config import circle_enlargement_factor, glorys_processed_root
from oxygen.core.detection import _format_detection_value, DetectionConfig
from oxygen.core.region import _current_region_key


def _occurrence_grid_display(profiles: pd.DataFrame, threshold: float, grid_step_deg: float,
                             min_profiles: int) -> tuple[dict, pd.DataFrame]:
    tag = _format_detection_value(float(threshold))
    lon_edges, lat_edges, grid = _build_euler_grid_edges(grid_step_deg)
    grid.update(lon_edges=lon_edges, lat_edges=lat_edges)
    count = _profile_counts(profiles, grid)
    positive = _profile_counts(profiles.loc[profiles[f'has_delta_do_{tag}']], grid)
    lon_edges, count, positive = _grid_to_lon360(lon_edges, count, positive)
    cells = np.argwhere(count > 0)
    table = pd.DataFrame({
        'lon_min': lon_edges[cells[:, 1]], 'lon_max': lon_edges[cells[:, 1] + 1],
        'lat_min': lat_edges[cells[:, 0]], 'lat_max': lat_edges[cells[:, 0] + 1],
        'eligible_profiles': count[cells[:, 0], cells[:, 1]].astype(int),
        f'do{tag}_profiles': positive[cells[:, 0], cells[:, 1]].astype(int),
    })
    table['shown'] = table['eligible_profiles'] >= int(min_profiles)
    table[f'do{tag}_occurrence'] = (table[f'do{tag}_profiles'] / table['eligible_profiles']).where(table['shown'])
    table = table.sort_values(['lat_min', 'lon_min']).reset_index(drop=True)
    grid = {'lon_edges': lon_edges, 'lat_edges': lat_edges, 'count': count, 'positive': positive}
    return grid, table


def _mean_eke_display(percentile: float) -> dict:
    eke_euler = remap_glorys_eke_to_euler_grid(
        load_glorys_eke_native(glorys_processed_root / 'eke.zarr', include_count=False),
        grid_step_deg=1.0, method='linear',
    )
    lon_edges, eke_grid = _grid_to_lon360(eke_euler['grid']['lon_edges'], eke_euler['eke_grid'])
    lat_edges = np.asarray(eke_euler['grid']['lat_edges'], dtype=float)
    return {
        'lon': 0.5 * (lon_edges[:-1] + lon_edges[1:]), 'lat': 0.5 * (lat_edges[:-1] + lat_edges[1:]),
        'eke': eke_grid, 'level': float(np.nanpercentile(eke_grid[np.isfinite(eke_grid) & (eke_grid > 0)], percentile)),
    }


def _draw_delta_do_trace(ax, construction: pd.Series, levels: pd.DataFrame) -> None:
    colors = _JOURNAL_COLORS
    depth = levels['depth_m'].to_numpy(float)
    oxygen = levels['do_umol_kg'].to_numpy(float)
    layer = levels['in_search_layer'].to_numpy(bool)
    peak = float(construction['peak_depth_m'])
    observed = float(construction['peak_do'])
    reference = float(construction['reference_do_at_peak'])
    ends_do = [float(construction['upper_endpoint_do']), float(construction['lower_endpoint_do'])]
    ends_depth = [float(construction['upper_endpoint_depth_m']), float(construction['lower_endpoint_depth_m'])]
    ax.plot(oxygen, depth, color=colors['muted'], lw=0.9, zorder=2)
    ax.plot(oxygen[layer], depth[layer], 'o', ms=1.7, mfc=colors['muted'], mec='none', zorder=2)
    ax.plot(ends_do, ends_depth, color=colors['ink'], lw=0.9, ls=(0, (3, 1.6)), zorder=2)
    ax.plot(ends_do, ends_depth, ls='none', marker='^', ms=4.2, mfc='white', mec=colors['ink'], mew=0.8,
            zorder=2)
    ax.annotate('', xy=(observed, peak), xytext=(reference, peak),
                arrowprops=dict(arrowstyle='<->', color=colors['accent'], lw=1.0, shrinkA=0, shrinkB=0),
                zorder=3)
    ax.plot(observed, peak, 'o', ms=3.6, mfc=colors['accent'], mec='white', mew=0.5, zorder=2)


def _draw_occurrence_map_panel(fig, grid: dict, points: pd.DataFrame, eke: dict, *, map_threshold: float,
                               point_threshold: float, min_profiles: int, grid_step_deg: float,
                               ke_box: tuple[float, float, float, float]) -> None:
    colors = _JOURNAL_COLORS
    pc = ccrs.PlateCarree()
    ax = _journal_map_axes(fig, _inch_rect(fig, 0.05, 0.8, 0.05, 0.08))
    mesh = _journal_occurrence_mesh(ax, grid['lon_edges'], grid['lat_edges'], grid['count'], grid['positive'],
                                    min_profiles)
    eke_color = .5 * np.ones(3) + .5 * np.asarray(to_rgb(colors['muted']))
    ax.contour(eke['lon'], eke['lat'], eke['eke'], levels=[eke['level']], colors=[eke_color],
               linewidths=.4,
               transform=pc, zorder=2)
    _journal_add_land(ax)
    bx, by = _box_outline(*ke_box)
    ax.plot(bx, by, color=colors['ink'], lw=0.8, transform=pc, zorder=5)
    point_color, _ = _journal_threshold_style(point_threshold)
    ax.scatter(points['lon'], points['lat'], s=2.2, color=point_color, edgecolors='white', linewidths=0.12,
               transform=pc, zorder=6)
    _journal_eke_hatch(ax, eke, color=eke_color)
    map_tag = _format_detection_value(float(map_threshold))
    point_tag = _format_detection_value(float(point_threshold))
    cax = _inch_axes(fig, 0.3, 0.55, width=2.1, height=0.085)
    _journal_occurrence_colorbar(
        fig, mesh, cax, f'ΔDO{map_tag} occurrence (%)\n{grid_step_deg:g}° cells with ≥{min_profiles} profiles'
    )
    eke_handle, handler_map = _journal_eke_hatch_legend('EKE >80th percentile', .45)
    eke_handle.set_edgecolor(eke_color)
    handles = _journal_occurrence_handles(map_threshold, min_profiles) + [
        Line2D([], [], ls='none', marker='o', ms=2.6, mfc=point_color, mec='white', mew=0.2,
               label=f'ΔDO{point_tag} profile'),
        eke_handle,
        Line2D([], [], color=colors['ink'], lw=0.8, label='KE box'),
    ]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=_inch_point(fig, 2.52, .70), ncol=2,
               fontsize=6.3, handlelength=1.4, handletextpad=.4, columnspacing=.85, labelspacing=.3,
               handler_map=handler_map, borderaxespad=0)


def export_argo_occurrence_sources(example_profile: int) -> None:
    """Export data for the peak definition, maps and EKE comparisons."""
    region_slug = _current_region_key()
    cfg = DetectionConfig()
    construction_dir = cfg.output_dir('delta_do_construction', region_slug)
    construction = pd.read_parquet(construction_dir / f'delta_do_construction_{int(example_profile)}.parquet')
    levels = pd.read_parquet(construction_dir / f'delta_do_construction_{int(example_profile)}_levels.parquet')
    occurrence_dir = cfg.output_dir('argo_do_occurrence', region_slug)
    profiles = pd.read_parquet(occurrence_dir / 'argo_do_occurrence_profiles.parquet')
    eke_bins = pd.read_parquet(cfg.output_dir('argo_do_occurrence_eke', region_slug) / 'argo_do_occurrence_eke_bins.parquet')
    _, grid_table = _occurrence_grid_display(profiles, 20, 3, 20)
    points = profiles.loc[profiles['has_delta_do_50'], ['lon', 'lat']].reset_index(drop=True)
    out_dir = cfg.output_dir('plot_argo_do_occurrence_overview', region_slug)
    sources = {
        'delta_do_construction_levels': levels,
        'delta_do_construction': construction,
        'occurrence_grid': grid_table,
        'point_positions': points,
        'eke_bins': eke_bins,
    }
    _journal_write_sources(out_dir, sources)


def _draw_eke_bin_panel(fig, table: pd.DataFrame) -> None:
    ax = _inch_axes(fig, 0.55, 0.62, 0.1, 0.34)
    thresholds = sorted(table['threshold_umol_kg'].unique())
    bins = sorted(table['eke_bin'].unique())
    x = np.arange(1, len(bins) + 1)
    for threshold in thresholds:
        sub = table[table['threshold_umol_kg'] == threshold].sort_values('eke_bin')
        color, marker = _journal_threshold_style(threshold)
        ax.plot(x, 100 * sub['occurrence_rate'], color=color, lw=1.3, zorder=2)
        ax.plot(x, 100 * sub['occurrence_rate'], marker, ms=4.2, mfc=color, mec='white', mew=0.5, zorder=3,
                label=f'ΔDO{_format_detection_value(float(threshold))}')
    ax.set_ylim(0, 5 * np.ceil(100 * table['occurrence_rate'].max() / 5))
    ax.yaxis.set_major_locator(MultipleLocator(5))
    step = 100 / len(bins)
    ax.set_xticks(x, [f'{step * k:g}–{step * (k + 1):g}' for k in range(len(bins))])
    ax.tick_params(axis='x', labelsize=6.2)
    ax.set_xlim(0.6, len(bins) + 0.4)
    ax.set_xlabel('Mean surface EKE percentile')
    ax.set_ylabel('Occurrence (%)')
    _journal_light_grid(ax, 'y')
    ax.legend(loc='upper left', fontsize=6.4, handletextpad=0.3)


def export_argo_eddy_setting_sources() -> None:
    """Export eddy associations and polarity contrasts."""
    region_slug = _current_region_key()
    cfg = DetectionConfig()
    relative = pd.read_parquet(cfg.output_dir('argo_do_occurrence_by_polarity', region_slug)
                               / 'argo_do_polarity_relative_occurrence.parquet')
    scopes = ['Global', 'KE', 'Outside KE']
    groups = relative[(np.isclose(relative['radius'].to_numpy(float), circle_enlargement_factor)
                       | relative['group'].eq('scv').to_numpy()) & relative['scope'].isin(scopes).to_numpy()]
    matched_scopes = [('Global', 'Global'), ('KE', 'KE'), ('Global excluding KE', 'Outside KE')]
    effects = pd.read_parquet(_scv_matched_effects_path(region_slug))
    matched = effects.loc[effects['queue'].eq('primary_metadata_supported') & effects['outcome'].eq('profile')
                          & effects['scope'].isin([scope for scope, _ in matched_scopes]),
                          ['queue', 'outcome', 'scope', 'threshold_umol_kg', 'n_anchor_profiles', 'scv_numerator',
                           'scv_rate', 'n_control_profiles', 'control_numerator', 'control_rate']]
    sources = {'relative_occurrence': groups, 'matched_occurrence': matched}
    _journal_write_sources(cfg.output_dir('plot_argo_do_occurrence_by_eddy_setting', region_slug), sources)


def plot_argo_do_occurrence_maps(
    thresholds: tuple[float, ...] = (20.0, 35.0, 50.0),
    grid_step_deg: float = 3.0,
    min_cell_profiles: int = 20,
    eke_percentile: float = 80.0,
    ke_lon_bounds: tuple[float, float] = (140.0, 170.0),
    ke_lat_bounds: tuple[float, float] = (25.0, 45.0),
    output_dir: str | Path | None = None,
    show_fig: bool = True,
    save_fig: bool = True,
    save_data: bool = True,
) -> dict:
    """Map observed peak fractions for each threshold."""

    region_slug = _current_region_key()
    cfg = DetectionConfig()
    profiles = pd.read_parquet(cfg.output_dir('argo_do_occurrence', region_slug) / 'argo_do_occurrence_profiles.parquet')
    eke = _mean_eke_display(eke_percentile)
    colors = _JOURNAL_COLORS
    pc = ccrs.PlateCarree()
    bx, by = _box_outline(*ke_lon_bounds, *ke_lat_bounds)
    rows = []
    with plt.rc_context(_journal_rc()):
        fig = plt.figure(figsize=(_JOURNAL_FULL_WIDTH_IN, 5.15))
        maps, strip = fig.subfigures(2, 1, height_ratios=[4.2, 0.95], hspace=0)
        cells = maps.subfigures(2, 2, wspace=0, hspace=0).ravel()
        mesh = None
        for cell, threshold, label in zip(cells[:3], thresholds, 'abc'):
            tag = _format_detection_value(float(threshold))
            grid, table = _occurrence_grid_display(profiles, threshold, grid_step_deg, min_cell_profiles)
            rows.append(table.assign(threshold_umol_kg=float(threshold)).rename(
                columns={f'do{tag}_profiles': 'positive_profiles', f'do{tag}_occurrence': 'occurrence'}
            ))
            ax = _journal_map_axes(cell, _inch_rect(cell, 0.05, 0.05, 0.05, 0.25))
            mesh = _journal_occurrence_mesh(ax, grid['lon_edges'], grid['lat_edges'], grid['count'], grid['positive'],
                                            int(min_cell_profiles))
            ax.contour(eke['lon'], eke['lat'], eke['eke'], levels=[eke['level']], colors=[colors['muted']],
                       linewidths=0.4, transform=pc, zorder=2)
            _journal_add_land(ax)
            ax.plot(bx, by, color=colors['ink'], lw=0.7, transform=pc, zorder=5)
            _journal_eke_hatch(ax, eke)
            ax.set_title(f"ΔDO{tag}: {int(profiles[f'has_delta_do_{tag}'].sum()):,} of {len(profiles):,} profiles",
                         fontsize=7, pad=3)
            _journal_panel_label(cell, f'({label})')

        cell = cells[3]
        ax = _journal_map_axes(cell, _inch_rect(cell, 0.05, 0.05, 0.05, 0.25))
        field = LinearSegmentedColormap.from_list(
            'eke', [colors['eke_low'], colors['DO20'], colors['DO35'], colors['DO50']]
        )
        eke_mesh = ax.pcolormesh(eke['lon'], eke['lat'], eke['eke'] * 1e4, cmap=field, norm=LogNorm(10, 3000),
                                 shading='nearest', transform=pc, zorder=1, rasterized=True)
        ax.contour(eke['lon'], eke['lat'], eke['eke'], levels=[eke['level']], colors=[colors['brick']],
                   linewidths=0.5, transform=pc, zorder=2)
        _journal_add_land(ax)
        ax.plot(bx, by, color=colors['ink'], lw=0.7, transform=pc, zorder=5)
        ax.set_title('Mean surface EKE, GLORYS 2002–2022', fontsize=7, pad=3)
        cax = _inch_axes(strip, 4.10, 0.66, width=2.20, height=0.08)
        cb = strip.colorbar(eke_mesh, cax=cax, orientation='horizontal')
        cb.outline.set_linewidth(0.4)
        cb.ax.tick_params(length=2, labelsize=6.3)
        cb.set_label('Mean surface EKE (cm$^2$ s$^{-2}$)', fontsize=6.6)
        _journal_panel_label(cell, '(d)')

        cax = _inch_axes(strip, 0.45, 0.66, width=2.2, height=0.08)
        _journal_occurrence_colorbar(
            strip, mesh, cax,
            'Anomaly occurrence (%)' ,
        )
        eke_handle, handler_map = _journal_eke_hatch_legend(f'EKE above {eke_percentile:g}th percentile, (a)–(c)', 0.4)
        handles = [
            Patch(facecolor=colors['zero'], edgecolor=colors['light'], lw=0.4,
                  label='0% occurrence'),
            Patch(facecolor=colors['sparse'], edgecolor='none',
                  label=f'<{int(min_cell_profiles)} profiles'),
            Line2D([], [], color=colors['ink'], lw=0.8, label='KE box'),
            eke_handle,
            Line2D([], [], color=colors['brick'], lw=0.6, label=f'EKE {eke_percentile:g}th percentile, (d)'),
        ]
        strip.legend(handles=handles, loc='center left', bbox_to_anchor=_inch_point(strip, 0.45, 0.17), ncol=3,
                     fontsize=6.3, handlelength=1.4, handletextpad=0.4, labelspacing=0.3, columnspacing=1.0,
                     handler_map=handler_map)
        out_dir = Path(output_dir) if output_dir is not None else cfg.output_dir('plot_argo_do_occurrence_maps', region_slug)
        figure_path = _journal_save(fig, out_dir, 'argo_do_occurrence_maps', show_fig, save_fig)

    sources = {
        'occurrence_grid_by_threshold': pd.concat(rows, ignore_index=True),
        'eke_percentile_level': pd.DataFrame({'eke_percentile': [float(eke_percentile)], 'eke_m2s2': [eke['level']],
                                              'eke_cm2s2': [eke['level'] * 1e4]}),
    }
    if save_data:
        _journal_write_sources(out_dir, sources)
    return {'sources': sources, 'eke_level': eke['level'], 'figure_path': figure_path, 'output_dir': str(out_dir)}


def _regional_share_table(region_year: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, tuple[float, ...]]:
    thresholds = tuple(sorted(float(t) for t in region_year['threshold_umol_kg'].unique()))
    totals = region_year.groupby(['region', 'threshold_umol_kg'])[['eligible_profiles', 'anomaly_profiles']].sum()
    table = pd.DataFrame({'eligible': totals.xs(thresholds[0], level='threshold_umol_kg')['eligible_profiles']})
    for threshold in thresholds:
        table[f'do{_format_detection_value(threshold)}'] = totals.xs(threshold, level='threshold_umol_kg')[
            'anomaly_profiles'
        ]
    table = table.reindex(list(_ARGO_OCCURRENCE_REGIONS)).rename(
        index={'KE': 'KE box', 'Pacific excluding KE': 'Pacific (excluding KE)'}
    )
    table.index.name = 'region'
    share = table / table.sum() * 100
    return share, table.join(share.add_suffix('_share_pct')).reset_index(), thresholds


def _draw_local_eke_overview_panel(fig, effects: pd.DataFrame, groups: list[str]) -> None:
    ax = _inch_axes(fig, 0.62, 0.62, 0.08, 0.34)
    _draw_local_eke_relative_panel(ax, effects, groups)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=6.2, handlelength=1.2,
              columnspacing=1.0)


def _draw_letter_do_definition(cell, construction: pd.Series, levels: pd.DataFrame) -> None:
    colors = _JOURNAL_COLORS
    depth = levels['depth_m'].to_numpy()
    oxygen = levels['do_umol_kg'].to_numpy()
    peak, half = construction.peak_depth_m, construction.half_window_m
    observed, reference = construction.peak_do, construction.reference_do_at_peak
    top, bottom = construction.search_layer_top_m, construction.search_layer_bottom_m
    ax = _inch_axes(cell, .46, .94, .08, .30)
    ax.axhspan(top, bottom, color=colors['band'], lw=0, zorder=0)
    orange = .86 * np.ones(3) + .14 * np.array(to_rgb(colors['accent']))
    ax.axhspan(peak - half, peak + half, color=orange, lw=0, zorder=.5)
    _draw_delta_do_trace(ax, construction, levels)
    xmin, xmax = np.nanmin(oxygen[depth <= 1200]) - 10, np.nanmax(oxygen) + 25
    ax.text(xmin + 3, peak - 12, f'ΔDO = {observed - reference:.0f}', ha='left', va='bottom',
            fontsize=7, color=colors['accent'])
    ax.text(xmax - 4, peak + half - 5, f'±{half:g} m', ha='right', va='bottom',
            fontsize=6.5, color=colors['accent'])
    ax.text(xmin + 3, top + 18, f'{top:,.0f}–{bottom:,.0f} m', ha='left', va='top',
            fontsize=6.4, color=colors['muted'])
    ax.set(xlim=(xmin, xmax), ylim=(1200, 0), xlabel=f'Oxygen ({_JOURNAL_UNIT})', ylabel='Depth (m)')
    ax.xaxis.set_major_locator(MultipleLocator(100))
    ax.yaxis.set_major_locator(MultipleLocator(300))
    ax.set_title('ΔDO definition', loc='left', fontsize=7.5, pad=5)
    handles = [
        Line2D([], [], color=colors['muted'], lw=.9, marker='o', ms=1.7, label='Valid observations'),
        Line2D([], [], ls='none', marker='^', ms=4.2, mfc='white', mec=colors['ink'], label='Reference minima'),
        Line2D([], [], color=colors['ink'], lw=.9, ls=(0, (3, 1.6)), label='Reference line'),
        Line2D([], [], ls='none', marker='o', ms=3.6, mfc=colors['accent'], mec='white', label='Local maximum'),
    ]
    cell.legend(handles=handles, loc='upper left', bbox_to_anchor=_inch_point(cell, .12, .62), fontsize=6.4,
                labelspacing=.28, handlelength=1.3, handletextpad=.4)


def _draw_letter_occurrence(outputs: Path, eke: dict):
    colors = _JOURNAL_COLORS
    overview = outputs / 'plot_argo_do_occurrence_overview'
    settings = outputs / 'plot_argo_do_occurrence_by_eddy_setting'
    construction = pd.read_csv(overview / 'delta_do_construction.csv').iloc[0]
    levels = pd.read_csv(overview / 'delta_do_construction_levels.csv')
    table = pd.read_csv(overview / 'occurrence_grid.csv')
    points = pd.read_csv(overview / 'point_positions.csv')
    ratios = pd.read_csv(settings / 'relative_occurrence.csv')
    rates = pd.read_csv(settings / 'matched_occurrence.csv')

    fig, cells = _journal_panel_grid([(3.32, (1.95, 5.05)), (2.50, 1), (2.22, 1)])
    _draw_letter_do_definition(cells[0], construction, levels)
    count, positive = np.zeros((60, 120)), np.zeros((60, 120))
    iy = np.rint((table.lat_min.to_numpy() + 90) / 3).astype(int)
    ix = np.rint(table.lon_min.to_numpy() / 3).astype(int)
    count[iy, ix], positive[iy, ix] = table.eligible_profiles, table.do20_profiles
    grid = {'lon_edges': np.arange(0, 361, 3.), 'lat_edges': np.arange(-90, 91, 3.),
            'count': count, 'positive': positive}
    _draw_occurrence_map_panel(cells[1], grid, points, eke, map_threshold=20, point_threshold=50,
                               min_profiles=20, grid_step_deg=3, ke_box=(140., 170., 25., 45.))
    _draw_group_ratio_facets(cells[2], ratios, ['Global', 'KE', 'Outside KE'])
    _draw_matched_occurrence_facets(cells[3], rates, [('Global', 'Global'), ('KE', 'KE'),
                                                     ('Global excluding KE', 'Outside KE')])
    ratio_keys = [
        Line2D([], [], marker=marker, ls='none', color=colors[key], ms=4.3, mec='white', mew=.35, label=name)
        for _, key, name, marker in _POLARITY_GROUP_STYLE
    ]
    matched_keys = [
        Patch(facecolor=colors['scv'], edgecolor=colors['scv'], label='SCV anchors'),
        Patch(facecolor=colors['neutral'], edgecolor=colors['muted'], hatch='//', lw=.45, label='Matched controls'),
    ]
    for cell, keys, extra_height in ((cells[2], ratio_keys, .50 - .36), (cells[3], matched_keys, .52 - .39)):
        width, height = _inch_size(cell)
        cell.legend(handles=keys, loc='center', bbox_to_anchor=_inch_point(cell, .55 + (width - .65) / 2, height - .145),
                    ncol=len(keys), fontsize=7, columnspacing=1.8, handletextpad=.35, handlelength=1.4, borderaxespad=0)
        for ax in cell.axes:
            rect = ax.get_position()
            rect.y1 += extra_height / height
            ax.set_position(rect)
    for cell, letter in zip(cells, 'abcd'):
        _journal_panel_label(cell, f'({letter})')
    return fig


def _draw_letter_eke(outputs: Path):
    colors = _JOURNAL_COLORS
    overview = outputs / 'plot_argo_do_occurrence_overview'
    local_eke = outputs / 'plot_argo_local_eke_association'
    bins = pd.read_csv(overview / 'eke_bins.csv')
    effects = pd.read_csv(local_eke / 'local_eke_effects.csv')
    distribution = pd.read_csv(local_eke / 'ratio_distribution.csv')

    fig, cells = _journal_panel_grid([(2.55, 2), (2.36, 1)])
    _draw_eke_bin_panel(cells[0], bins)
    cells[0].axes[0].set_ylabel('Anomaly occurrence (%)')
    ax = _inch_axes(cells[1], .60, .60, .15, .22)
    edges = np.r_[distribution.log2_ratio_low, distribution.log2_ratio_high.iloc[-1]]
    centers = .5 * (edges[:-1] + edges[1:])
    negative, positive = distribution.density_matched_other, distribution.density_delta_do35
    _draw_local_eke_distribution(ax, centers, positive, negative)
    ax.set(xlim=(edges[0], edges[-1]), ylim=(0, 1.32 * max(positive.max(), negative.max())),
           xlabel='log$_2$($E_{obs}$ / $E_{norm}$)', ylabel='Probability density')
    ax.legend(loc='upper left', fontsize=6.3, handlelength=1.4)
    _draw_local_eke_overview_panel(cells[2], effects, ['Global', 'KE', 'Outside KE', *_LOCAL_EKE_REGION_GROUPS])
    ax = cells[2].axes[0]
    ax.set_ylabel('Relative increase in\nelevated-EKE frequency (%)')
    ax.axvline(2.5, color=colors['grid'], lw=.7, zorder=0)
    for cell, letter in zip(cells, 'abc'):
        _journal_panel_label(cell, f'({letter})')
    return fig
