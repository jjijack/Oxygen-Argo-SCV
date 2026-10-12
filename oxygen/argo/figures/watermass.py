"""Core oxygen decomposition, hydrographic analogs and surface-water maps."""

from pathlib import Path

import cartopy.crs as ccrs
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, Normalize, to_rgb
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

from oxygen.argo.figures.journal import (
    _JOURNAL_COLORS,
    _JOURNAL_UNIT,
    _box_outline,
    _grid_to_lon360,
    _inch_axes,
    _inch_point,
    _inch_rect,
    _inch_size,
    _journal_add_land,
    _journal_light_grid,
    _journal_map_axes,
    _journal_panel_grid,
    _journal_panel_label,
    _journal_write_sources,
)
from oxygen.argo.scv.watermass import _scv_watermass_config
from oxygen.core.detection import DetectionConfig
from oxygen.core.region import _current_region_key


def _surface_match_rgba(fields: dict, measure: str, kinds: tuple[str, ...],
                       vmax: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    lon_edges = np.r_[fields['lon'] - 0.5, fields['lon'][-1] + 0.5]
    lat_edges = np.r_[fields['lat'] - 0.5, fields['lat'][-1] + 0.5]
    opacity = lambda x: np.interp(np.clip(x, 0.0, 1.0), [0.0, 0.5, 1.0], [0.0, 0.35, 0.95])
    rgb = np.ones(fields[f'{measure}_{kinds[0]}'].shape + (3,))
    present = np.zeros(rgb.shape[:2], dtype=bool)
    cmaps = {}
    for kind in kinds:
        percent = 100 * fields[f'{measure}_{kind}'] / fields[f'n_{kind}']
        color = np.asarray(to_rgb(_JOURNAL_COLORS[kind]))
        alpha = opacity(percent / vmax)[..., None]
        rgb = rgb * (1 - alpha) + color * alpha
        present |= percent > 0
        ramp = opacity(np.linspace(0.0, 1.0, 256))[:, None]
        cmaps[kind] = ListedColormap(1 - ramp + ramp * color)
    rgba = np.concatenate([rgb, present[..., None].astype(float)], axis=-1)
    lon360, rgba = _grid_to_lon360(lon_edges, rgba)
    return lon360, lat_edges, rgba, cmaps


def _draw_core_oxygen_decomposition_panel(fig, sets: pd.DataFrame, summary: pd.DataFrame,
                                          rng: np.random.Generator,
                                          highlights: list[tuple[str, pd.Index, str]] = ()) -> None:
    colors = _JOURNAL_COLORS
    quantities = (('do_contrast_isopycnal', 1.0, 'δO$_2$'), ('o2sat_contrast_isopycnal', 1.0, 'δO$_{2{,}sat}$'),
                  ('aou_contrast_isopycnal', -1.0, '−δAOU'))
    stats = summary.set_index(['quantity', 'group'])
    ax = _inch_axes(fig, 0.62, 0.55, 0.08, 0.2)
    ax.axhline(0, color=colors['muted'], lw=0.6, zorder=1)
    ax.axvline(3.15, color=colors['grid'], lw=0.6, zorder=0)
    ticks, labels = [], []
    for k, kind in enumerate(('minty', 'spicy')):
        frame = sets[sets['type'] == kind]
        for j, (column, sign, label) in enumerate(quantities):
            x0 = 3.9 * k + 1.15 * j
            values = sign * frame[column].to_numpy(float)
            x = x0 + rng.uniform(-0.26, 0.26, len(values))
            marker, size = ('o', 5) if kind == 'minty' else ('^', 7)
            ax.scatter(x, values, s=size, marker=marker, color=colors[kind], alpha=0.5, linewidths=0, zorder=3)
            for _, numbers, color in highlights if kind == 'spicy' else ():
                chosen = frame['anchor_profile_number'].isin(numbers).to_numpy()

                ax.scatter(x[chosen], values[chosen], s=9, marker='^', color='white', linewidths=0, zorder=3.5)
                ax.scatter(x[chosen], values[chosen], s=9, marker='^', color=color, alpha=0.75, linewidths=0,
                           zorder=4)
            row = stats.loc[(column, kind)]
            median = sign * row['median']
            low, high = sorted((sign * row['ci_low'], sign * row['ci_high']))
            ax.plot([x0 - 0.3, x0 + 0.3], [median, median], color=colors['ink'], lw=1.2, zorder=5)
            ax.errorbar(x0 + 0.4, median, yerr=[[median - low], [high - median]], fmt='none', ecolor=colors['ink'],
                        elinewidth=0.8, capsize=1.8, capthick=0.8, zorder=5)
            ticks.append(x0)
            labels.append(label)
        ax.text(3.9 * k + 1.15, -0.15, kind.capitalize(), transform=ax.get_xaxis_transform(), ha='center', va='top',
                fontsize=7.5, color=colors[kind], fontweight='bold')
    ax.set_xticks(ticks, labels)
    ax.tick_params(axis='x', length=0)
    ax.set_xlim(-0.6, 6.8)
    ax.set_ylim(-115, 110)
    ax.yaxis.set_major_locator(MultipleLocator(50))
    ax.set_ylabel(f'Anchor − control contrast\n({_JOURNAL_UNIT})')
    _journal_light_grid(ax, 'y')


def _draw_surface_match_map_panel(fig, fields: dict, cores: pd.DataFrame, ke_box: tuple[float, float, float, float],
                                  vmax: float, highlights: list[tuple[str, pd.Index, str]] = ()) -> None:
    colors = _JOURNAL_COLORS
    pc = ccrs.PlateCarree()
    ax = _journal_map_axes(fig, _inch_rect(fig, 0.05, 0.77, 0.05, 0.1))
    lon_edges, lat_edges, rgba, cmaps = _surface_match_rgba(fields, 'closest', ('minty', 'spicy'), vmax)
    ax.pcolormesh(lon_edges, lat_edges, rgba, transform=pc, zorder=1)
    _journal_add_land(ax)
    bx, by = _box_outline(*ke_box)
    ax.plot(bx, by, color=colors['ink'], lw=0.8, transform=pc, zorder=5)
    valid = cores.dropna(subset=['sigma0_core', 'spice_core'])
    for kind, marker, size in (('minty', 'o', 4.5), ('spicy', '^', 5.5)):
        sub = valid[valid['type'] == kind]
        ax.scatter(sub['lon'], sub['lat'], s=size, marker=marker, color=colors[kind], edgecolors='white',
                   linewidths=0.25, transform=pc, zorder=6)
    for _, numbers, color in highlights:
        sub = valid[valid['profile_number'].isin(numbers)]
        ax.scatter(sub['lon'], sub['lat'], s=9, marker='^', color=color, edgecolors='white', linewidths=0.3,
                   transform=pc, zorder=7)
    for k, kind in enumerate(('minty', 'spicy')):
        cax = _inch_axes(fig, 0.6 + 2.1 * k, 0.52, width=1.75, height=0.08)
        top = 100 * fields[f'closest_{kind}'].max() / fields[f'n_{kind}']
        cb = fig.colorbar(ScalarMappable(norm=Normalize(0, vmax), cmap=cmaps[kind]), cax=cax, orientation='horizontal',
                          extend='max' if top > vmax else 'neither')
        cb.outline.set_linewidth(0.4)
        cb.ax.tick_params(length=2, labelsize=6.3)
        cb.set_label(f'{kind.capitalize()} SCV cores matched (%)', fontsize=6.6, labelpad=2)
    handles = [
        Line2D([], [], ls='none', marker='o', ms=3.2, mfc=colors['minty'], mec='white', mew=0.25, label='Minty SCV'),
        *[Line2D([], [], ls='none', marker='^', ms=3.9, mfc=color, mec='white', mew=0.25, label=label)
          for label, _, color in highlights],
        Line2D([], [], ls='none', marker='^', ms=3.6, mfc=colors['spicy'], mec='white', mew=0.25,
               label='Other spicy SCVs' if highlights else 'Spicy SCV'),
        Line2D([], [], ls='none', marker='o', ms=2.4, mfc=colors['neutral'], mec='none',
               label='Climatology at profile locations (b)'),
        Line2D([], [], color=colors['ink'], lw=0.8, label='KE box'),
    ]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=_inch_point(fig, 4.95, 0.84),
               fontsize=6.3, handlelength=1.4, handletextpad=0.5, labelspacing=0.3)


_SPICY_STRUCTURE_STYLE = {'o2_rich_core': ('O$_2$-rich core', 'spicy_o2_rich'),
                          'low_o2_core': ('Strongly O$_2$-depleted core', 'spicy_low_o2')}


def _load_scv_core_oxygen_structure(region_slug: str) -> pd.DataFrame:
    path = DetectionConfig().output_dir('scv_core_oxygen_structure', region_slug)
    return pd.read_parquet(path / 'scv_core_oxygen_structure.parquet')


def _spicy_structure_groups(structure: pd.DataFrame) -> list[tuple[str, pd.Index, str]]:
    return [(label, pd.Index(structure.loc[structure['oxygen_structure'].eq(name), 'profile_number']),
             _JOURNAL_COLORS[color_key]) for name, (label, color_key) in _SPICY_STRUCTURE_STYLE.items()]


def _core_analog_comparisons(analog: pd.DataFrame, sets: pd.DataFrame) -> pd.DataFrame:
    core = analog.loc[analog['location'].eq('core') & analog['variant'].isin(['analog', 'positional'])]
    return core.merge(sets[['match_set_id', 'anchor_profile_number']], on='match_set_id', validate='many_to_one')


def export_scv_core_sources() -> None:
    """Export core oxygen, saturation and AOU contrasts."""
    region_slug = _current_region_key()
    cfg = DetectionConfig()
    contrast_dir = cfg.output_dir('scv_core_oxygen_contrast', region_slug)
    sets = pd.read_parquet(contrast_dir / 'scv_core_oxygen_contrast_sets.parquet')
    summary = pd.read_parquet(contrast_dir / 'scv_core_oxygen_contrast_summary.parquet')
    analog = pd.read_parquet(cfg.output_dir('scv_isopycnal_analog', region_slug) / 'scv_isopycnal_analog_sets.parquet')
    surface_dir = cfg.output_dir('scv_surface_matches', region_slug)
    with np.load(surface_dir / 'scv_surface_match_fields.npz') as arrays:
        fields = dict(arrays)
    cores = pd.read_parquet(surface_dir / 'scv_surface_match_cores.parquet')
    structure = _load_scv_core_oxygen_structure(region_slug)
    spicy = structure[structure['type'].eq('spicy')]
    quantities = ['do_contrast_isopycnal', 'o2sat_contrast_isopycnal', 'aou_contrast_isopycnal']

    grid_cells = np.argwhere((fields['density_minty'] > 0) | (fields['density_spicy'] > 0))
    sources = {
        'core_decomposition': sets[['match_set_id', 'anchor_profile_number', 'anchor_platform_number', 'type',
                                      'region', 'basin', 'core_ts_supported', 'ts_gap_db', 'ts_gap_limit_db',
                                      'sigma0_core', *quantities]],
        'core_decomposition_summary': summary[summary['quantity'].isin(quantities)],
        'observed_vs_expected': _core_analog_comparisons(analog, sets),
        'surface_match_grid': pd.DataFrame({
            'lat': fields['lat'][grid_cells[:, 0]], 'lon': fields['lon'][grid_cells[:, 1]],
            **{key: fields[key][grid_cells[:, 0], grid_cells[:, 1]]
               for key in ('density_minty', 'density_spicy', 'closest_minty', 'closest_spicy')},
        }),
        'scv_cores': cores,
        'spicy_oxygen_structure': spicy.drop(columns='type').assign(
            matched_anchor=spicy['profile_number'].isin(sets['anchor_profile_number'])),
    }
    _journal_write_sources(cfg.output_dir('plot_scv_core_watermass', region_slug), sources)


def _analog_variant_label(name: str, wm_cfg: dict) -> str:
    if name == 'analog':
        return f"Main: ±{float(wm_cfg['analog_spice_tolerance']):g}, {int(wm_cfg['analog_cells'])} cells"
    if name == 'regression':
        return f"Local regression, {float(wm_cfg['regression_radius_km']):,.0f} km"
    if name == 'positional':
        return 'Climatology at profile locations'
    parts = name.split('_')[1:]
    text = [f'±{float(p[3:]):.2f}' for p in parts if p.startswith('tol')]
    text += [f'{int(p[1:])} cells' for p in parts if p.startswith('k')]
    return 'Analog: ' + ', '.join(text)


def _analog_variant_summary(summary: pd.DataFrame, wm_cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    variants = [v for v in summary['variant'].unique() if v.startswith('analog_')]
    order = (['analog'] + sorted([v for v in variants if '_tol' in v], key=lambda v: float(v.split('_tol')[1].split('_')[0]))
             + sorted([v for v in variants if '_tol' not in v], key=lambda v: int(v.split('_k')[1]))
             + ['regression', 'positional'])
    rows = summary[summary['location'].eq('core') & summary['group'].isin(['minty', 'spicy'])
                   & summary['variant'].isin(order)].copy()
    rows['label'] = rows['variant'].map(lambda v: _analog_variant_label(v, wm_cfg))
    return rows, order


def _draw_analog_variant_panel(fig, variant_summary: pd.DataFrame, order: list[str], wm_cfg: dict) -> None:
    colors = _JOURNAL_COLORS
    ax = _inch_axes(fig, 1.75, 0.5, 1.85, 0.2)
    ypos = {variant: len(order) - k for k, variant in enumerate(order)}
    for kind, dy in (('minty', 0.16), ('spicy', -0.16)):
        rows = variant_summary[variant_summary['group'].eq(kind)]
        observed = rows.loc[rows['variant'].eq('analog'), 'observed_do_contrast_median'].iloc[0]
        ax.axvline(observed, color=colors[kind], lw=0.8, ls=(0, (3, 1.5)), zorder=1)
        for row in rows.itertuples():
            y = ypos[row.variant] + dy
            ax.errorbar(row.expected_o2_median, y,
                        xerr=[[row.expected_o2_median - row.expected_o2_ci_low],
                              [row.expected_o2_ci_high - row.expected_o2_median]],
                        fmt='o', ms=3.4, color=colors[kind], mec='white', mew=0.3, elinewidth=0.8, capsize=1.5,
                        zorder=3)
            ax.text(1.02, y, f'ρ = {row.spearman_do:.2f}'.replace('-', '−'), transform=ax.get_yaxis_transform(),
                    ha='left', va='center', fontsize=6.0, color=colors[kind])
    ax.axvline(0, color=colors['muted'], lw=0.6, zorder=0)
    ax.set_yticks(list(ypos.values()), [_analog_variant_label(v, wm_cfg) for v in ypos])
    ax.tick_params(axis='y', length=0, labelsize=6.3)
    ax.set_ylim(0.4, len(order) + 0.6)
    ax.set_xlabel(f'WOA23 oxygen contrast ({_JOURNAL_UNIT})')
    _journal_light_grid(ax, 'x')
    handles = [Line2D([], [], color=colors[kind], lw=0.8, ls=(0, (3, 1.5)), label=f'{kind.capitalize()} observed')
               for kind in ('minty', 'spicy')]
    ax.legend(handles=handles, loc='center left', bbox_to_anchor=(1.17, 0.5), fontsize=6.2)


def export_scv_watermass_sources() -> None:
    """Export hydrographic analogs and winter surface matches."""
    region_slug = _current_region_key()
    cfg = DetectionConfig()
    wm_cfg = _scv_watermass_config()
    analog_summary = pd.read_parquet(cfg.output_dir('scv_isopycnal_analog', region_slug)
                                       / 'scv_isopycnal_analog_summary.parquet')
    analog_variants, _ = _analog_variant_summary(analog_summary, wm_cfg)
    source = cfg.output_dir('scv_surface_matches', region_slug)
    lens_background = pd.read_parquet(source / 'scv_surface_match_lens_background.parquet')
    main_tolerance = float(wm_cfg['surface_spice_tolerance'])
    pairs = lens_background[lens_background['months'].eq('late_winter')
                            & lens_background['spice_tolerance'].eq(main_tolerance)].dropna(
        subset=['lens_minus_background_deg'])
    _journal_write_sources(cfg.output_dir('plot_scv_watermass_details', region_slug),
                           {'analog_variants': analog_variants, 'lens_background': pairs})


def _letter_type_handles(highlights) -> list:
    colors = _JOURNAL_COLORS
    return [
        Line2D([], [], ls='none', marker='o', ms=3.5, mfc=colors['minty'], mec='white', mew=.25, label='Minty'),
        *[Line2D([], [], ls='none', marker='^', ms=4, mfc=color, mec='white', mew=.25, label=name)
          for name, _, color in highlights],
        Line2D([], [], ls='none', marker='^', ms=4, mfc=colors['spicy'], mec='white', mew=.25, label='Other spicy'),
    ]


def _draw_letter_analog_scatter(cell, analog: pd.DataFrame, highlights, *, aou: bool) -> None:
    colors = _JOURNAL_COLORS
    if aou:
        x, y, quantity, title = 'expected_aou_contrast', 'observed_aou_contrast', '−δAOU', 'AOU'
        sign = -1
    else:
        x, y, quantity, title = 'expected_o2_contrast', 'observed_do_contrast', 'oxygen contrast', 'Oxygen'
        sign = 1
    width, height = _inch_size(cell)
    scale = (height - .54 - .21) / 230
    plot_width = 290 * scale
    left = (width - plot_width) / 2 if aou else 1.03
    ax = _inch_axes(cell, left, .54, width=plot_width, height=230 * scale)
    one = (-120, 110)
    ax.plot(one, one, color=colors['muted'], lw=.7, ls=(0, (3, 1.5)), zorder=1)
    ax.axhline(0, color=colors['grid'], lw=.6, zorder=0)
    ax.axvline(0, color=colors['grid'], lw=.6, zorder=0)
    positional = analog.loc[analog.variant.eq('positional')]
    thermohaline = analog.loc[analog.variant.eq('analog')]
    ax.scatter(sign * positional[x], sign * positional[y], s=4, color=colors['neutral'], alpha=.8, lw=0, zorder=2)
    for kind, marker, size in (('minty', 'o', 11), ('spicy', '^', 13)):
        rows = thermohaline.loc[thermohaline.type.eq(kind)]
        ax.scatter(sign * rows[x], sign * rows[y], s=size, marker=marker, color=colors[kind],
                   edgecolors='white', lw=.3, zorder=3)
    for _, profiles, color in highlights:
        rows = thermohaline.loc[thermohaline.anchor_profile_number.isin(profiles)]
        ax.scatter(sign * rows[x], sign * rows[y], s=16, marker='^', color=color, edgecolors='white', lw=.3, zorder=5)
    ax.set(xlim=(-180, 110), ylim=(-120, 110), xlabel=f'WOA23 {quantity} ({_JOURNAL_UNIT})',
           ylabel=f'Observed core {quantity}\n({_JOURNAL_UNIT})')
    ax.xaxis.set_major_locator(MultipleLocator(50))
    ax.yaxis.set_major_locator(MultipleLocator(50))
    ax.yaxis.labelpad = 1
    ax.set_title(title, fontsize=7.5, pad=5)
    at = -100 if aou else -62.5
    ax.annotate('1:1', (at, at), xytext=(-5, 8) if aou else (4, -2), textcoords='offset points',
                ha='right' if aou else 'left', va='bottom' if aou else 'top', fontsize=6.3, color=colors['muted'])


def _draw_letter_analog_map(analog: pd.DataFrame, fields: dict, cores: pd.DataFrame, highlights):
    colors = _JOURNAL_COLORS
    fig, cells = _journal_panel_grid([(3.26, 1), (3.60, 1)])
    _draw_letter_analog_scatter(cells[0], analog, highlights, aou=True)
    cell = cells[1]
    _draw_surface_match_map_panel(cell, fields, cores, (140., 170., 25., 45.), 15., highlights)
    for legend in list(cell.legends):
        legend.remove()
    gray = Line2D([], [], ls='none', marker='o', ms=2.4, mfc=colors['neutral'], mec='none', label='Local climatology')
    ke_box = Line2D([], [], color=colors['ink'], lw=.8, label='KE box')
    cell.legend(handles=[*_letter_type_handles(highlights), gray, ke_box],
                loc='upper left', bbox_to_anchor=_inch_point(cell, 5.20, .84), fontsize=6.3,
                handlelength=1.4, handletextpad=.5, labelspacing=.3)
    for ax in cell.axes[1:]:
        ax._colorbar.set_ticks([0, 5, 10, 15])
    for panel, letter in zip(cells, 'ab'):
        _journal_panel_label(panel, f'({letter})')
    return fig


def _draw_letter_watermass_details(outputs: Path, analog: pd.DataFrame, cores: pd.DataFrame, highlights):
    colors = _JOURNAL_COLORS
    wm_cfg = _scv_watermass_config()
    variants, order = _analog_variant_summary(
        pd.read_csv(outputs / 'plot_scv_watermass_details/analog_variants.csv'), wm_cfg)

    fig, cells = _journal_panel_grid([(2.89, 1), (2.52, 1), (2.72, 1)])
    _draw_letter_analog_scatter(cells[0], analog, highlights, aou=False)
    gray = Line2D([], [], ls='none', marker='o', ms=2.8, mfc=colors['neutral'], mec='none',
                  label='Local climatology')
    cells[0].legend(handles=[*_letter_type_handles(highlights), gray], loc='center left',
                    bbox_to_anchor=(.65, .54), fontsize=6.6, handlelength=1.2,
                    handletextpad=.5, labelspacing=.5, borderpad=0, alignment='left')
    _draw_analog_variant_panel(cells[1], variants, order, wm_cfg)

    matched = cores.loc[np.isfinite(cores['closest_mean_abs_lat'])]
    north_atlantic = matched.loc[matched['basin'].eq('Atlantic') & matched['lat'].gt(0)]
    rng = np.random.default_rng(23)
    ax = _inch_axes(cells[2], 1.23, .55, .68, .31)
    ax.spines['left'].set_visible(False)
    ax.set(xlim=(20, 71), ylim=(-.18, 4.55))
    ticks = np.arange(20, 71, 10)
    ax.set_xticks(ticks, [f'{tick}°' for tick in ticks])
    ax.set_xlabel('Mean absolute latitude of surface matches', labelpad=5)
    ax.set_axisbelow(True)
    ax.grid(axis='x', linewidth=.46, color=colors['grid'])
    ax.axhline(2.16, color=colors['light'], linewidth=.55)
    rows = (3.55, 2.68, 1.17, .30)
    for title, group, heading, centers in (
        ('Global', matched, 4.34, rows[:2]),
        ('North Atlantic', north_atlantic, 1.91, rows[2:]),
    ):
        ax.text(-.20, heading, title, transform=ax.get_yaxis_transform(), weight='bold',
                va='center', fontsize=7.6)
        for kind, marker, center in zip(('minty', 'spicy'), ('o', '^'), centers):
            latitude = group.loc[group['type'].eq(kind), 'closest_mean_abs_lat'].to_numpy()
            if not latitude.size:
                continue
            median = np.median(latitude)
            jitter = rng.uniform(-.16, .16, size=latitude.size)
            ax.scatter(latitude, center + jitter, marker=marker, s=7.2, color=colors[kind],
                       alpha=.43, edgecolors='none', zorder=2)
            ax.vlines(median, center - .18, center + .18, color=colors[kind], linewidth=1.5, zorder=3)
            ax.text(median, center + .24, f'{median:.1f}°', ha='center', va='bottom',
                    weight='bold', fontsize=7.1, zorder=4)
    ax.set_yticks(rows, ['Minty', 'Spicy'] * 2)
    ax.tick_params(axis='y', length=0, pad=6)
    for cell, letter in zip(cells, 'abc'):
        _journal_panel_label(cell, f'({letter})')
    return fig
