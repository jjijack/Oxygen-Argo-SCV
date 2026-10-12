"""SCV case profiles and local oxygen–temperature–salinity comparisons."""


from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

from oxygen.argo.argo_io import load_argo_data
from oxygen.argo.cases import _profile_value_on_isopycnal
from oxygen.argo.catalog import _do_threshold_anomaly_lookup, build_argo_profile_eligibility_table
from oxygen.argo.figures.journal import (
    _JOURNAL_COLORS,
    _JOURNAL_UNIT,
    _inch_axes,
    _inch_size,
    _journal_panel_grid,
    _journal_panel_label,
    _journal_ts_axes,
    _journal_write_sources,
    _unicode_signed,
)
from oxygen.argo.figures.watermass import (
    _SPICY_STRUCTURE_STYLE,
    _draw_core_oxygen_decomposition_panel,
    _letter_type_handles,
    _load_scv_core_oxygen_structure,
)
from oxygen.argo.occurrence import _argo_qualified_profile_mask
from oxygen.argo.scv.effects import (
    _scv_matched_queue_display,
    _scv_matched_queue_path,
    _scv_queue_profile_columns,
)
from oxygen.argo.scv.identity import _scv_anchor_lens_records
from oxygen.core.config import _scv_matched_control_config
from oxygen.core.detection import _format_detection_value, DetectionConfig
from oxygen.core.geo import great_circle_distance_m
from oxygen.core.region import _current_region_key
from oxygen.core.stats import _stable_analysis_seed


def _scv_case_local_profiles(anchor_profile: int, anchor: pd.Series, radius_km: float,
                             days: int) -> tuple[pd.DataFrame, dict[int, dict]]:
    date = pd.Timestamp(anchor['date']).normalize()
    start, end = date - pd.Timedelta(days=int(days)), date + pd.Timedelta(days=int(days))
    eligibility = build_argo_profile_eligibility_table(
        anomaly_min_depth=float(DetectionConfig().anomaly_min_depth)
    )
    qualified = set(eligibility.loc[_argo_qualified_profile_mask(eligibility), 'Profile_number'].astype(int))
    parts = []
    for year in range(start.year, end.year + 1):
        heads = load_argo_data(year).drop_duplicates('Profile_number').reset_index(drop=True)
        dates = pd.to_datetime(dict(year=heads['Year'], month=heads['Month'], day=heads['Day']))
        distance_km = great_circle_distance_m(heads['Longitude'].to_numpy(float), heads['Latitude'].to_numpy(float),
                                              float(anchor['lon']), float(anchor['lat'])) / 1e3
        numbers = heads['Profile_number'].astype(int)
        keep = (dates.between(start, end).to_numpy() & (distance_km <= float(radius_km))
                & numbers.isin(qualified).to_numpy() & (numbers != int(anchor_profile)).to_numpy())
        parts.append(pd.DataFrame({
            'year': year, 'profile_number': numbers[keep].to_numpy(),
            'platform_number': heads.loc[keep, 'Platform_number'].astype(int).to_numpy(),
            'date': dates[keep].to_numpy(), 'lon': heads.loc[keep, 'Longitude'].to_numpy(float),
            'lat': heads.loc[keep, 'Latitude'].to_numpy(float), 'distance_km': distance_km[keep],
        }))
    local = pd.concat(parts, ignore_index=True)
    local['days_from_anchor'] = (local['date'] - date).dt.days
    return local, _scv_queue_profile_columns(local)


def _depth_oxygen_band(profiles: dict[int, dict], grid: np.ndarray, min_profiles: int = 5) -> pd.DataFrame:
    stack = np.vstack([np.interp(grid, col['depth'], col['do'], left=np.nan, right=np.nan)
                       for col in profiles.values()])
    count = np.isfinite(stack).sum(axis=0)
    percentiles = np.full((3, grid.size), np.nan)
    enough = count >= min_profiles
    percentiles[:, enough] = np.nanpercentile(stack[:, enough], [10, 50, 90], axis=0)
    return pd.DataFrame({'depth_m': grid, 'do_p10': percentiles[0], 'do_median': percentiles[1],
                         'do_p90': percentiles[2], 'n_profiles': count})


def _draw_scv_case_local_oxygen_panel(fig, case: pd.Series, anchor: dict, local: pd.DataFrame,
                                      columns: dict, band: pd.DataFrame, xlim: tuple,
                                      title: tuple[str, str]) -> None:
    colors = _JOURNAL_COLORS
    color, light, title_color, _ = _scv_case_style(case)
    w, h = _inch_size(fig)
    heading, subtitle = title
    fig.text(0.36 / w, 1 - 0.05 / h, heading, ha='left', va='top', fontsize=7.5,
             color=title_color, fontweight='bold')
    fig.text(0.36 / w, 1 - 0.21 / h, subtitle, ha='left', va='top', fontsize=6.8, color=colors['muted'])
    ax = _inch_axes(fig, 0.55, 0.42, 0.15, 0.42)
    ax.axhspan(case['lens_top_depth_m'], case['lens_bottom_depth_m'], color=light, alpha=0.7, lw=0, zorder=0)
    ax.fill_betweenx(band['depth_m'], band['do_p10'], band['do_p90'], color=colors['grid'], alpha=0.9, lw=0,
                     zorder=0.5)
    ax.plot(band['do_median'], band['depth_m'], color=colors['neutral'], lw=0.9, zorder=1)
    for pn in local.loc[local['highlighted'], 'profile_number']:
        col = columns[int(pn)]
        ax.plot(col['do'], col['depth'], color=color, lw=0.5, alpha=0.3, zorder=2)
    ax.plot(anchor['do'], anchor['depth'], color=color, lw=1.5, zorder=4)
    ax.axhline(case['core_depth_m'], color=color, lw=0.7, ls=(0, (4, 2)), zorder=3)

    for fill, order in (('white', 5), ('none', 7)):
        ax.plot(case['do_anchor_core_depth'], case['core_depth_m'], 'D', ms=3.4, mfc=fill, mec=color, mew=0.9,
                zorder=order, clip_on=False)
    ax.plot(case['peak_do'], case['peak_depth_m'], 'o', ms=3.6, mfc=colors['ink'], mec='white', mew=0.4, zorder=6,
            clip_on=False)
    ax.text(0.98, 0.025, f"δO$_{{2,core}}$ = {_unicode_signed(case['do_contrast_isopycnal'], 1)}", ha='right', va='bottom',
            transform=ax.transAxes, fontsize=6.6, bbox={'facecolor': 'white', 'alpha': 0.9, 'edgecolor': 'none',
                                                         'pad': 1.3})
    ax.set_ylim(1000, 0)
    ax.set_xlim(*xlim)
    ax.xaxis.set_major_locator(MultipleLocator(50))
    ax.yaxis.set_major_locator(MultipleLocator(200))
    ax.set_xlabel(f'Dissolved oxygen ({_JOURNAL_UNIT})')
    ax.set_ylabel('Depth (m)')


def _draw_scv_case_local_ts_panel(fig, case: pd.Series, anchor: dict, local: pd.DataFrame, columns: dict,
                                  depth_range: tuple, s_lim: tuple, t_lim: tuple) -> None:
    colors = _JOURNAL_COLORS
    color = _scv_case_style(case)[0]
    ax = _inch_axes(fig, 0.55, 0.42, 0.15, 0.22)
    _journal_ts_axes(ax, float(case['lon']), float(case['lat']), s_lim, t_lim, (22.0, 28.0), label_frac=0.62)

    def within(col: dict, low: float, high: float) -> dict:
        keep = (col['depth'] >= low) & (col['depth'] <= high)
        return {var: col[var][keep] for var in ('salinity', 'theta')}

    for pn in local['profile_number']:
        seg = within(columns[int(pn)], *depth_range)
        ax.scatter(seg['salinity'], seg['theta'], s=0.6, color=colors['neutral'], alpha=0.35, linewidths=0,
                   zorder=1)
    for pn in local.loc[local['highlighted'], 'profile_number']:
        seg = within(columns[int(pn)], *depth_range)
        ax.plot(seg['salinity'], seg['theta'], color=color, lw=0.5, alpha=0.3, zorder=2)
    seg = within(anchor, *depth_range)
    ax.plot(seg['salinity'], seg['theta'], color=color, lw=1.2, zorder=4)
    seg = within(anchor, case['lens_top_depth_m'], case['lens_bottom_depth_m'])
    ax.plot(seg['salinity'], seg['theta'], color=color, lw=2.6, alpha=0.35, zorder=3, solid_capstyle='round')
    for fill, order in (('white', 5), ('none', 7)):
        ax.plot(case['salinity_anchor_core_depth'], case['theta_anchor_core_depth'], 'D', ms=3.4, mfc=fill, mec=color,
                mew=0.9, zorder=order)
    ax.plot(case['peak_salinity'], case['peak_theta'], 'o', ms=3.6, mfc=colors['ink'], mec='white', mew=0.4,
            zorder=6)


def export_scv_case_sources(
    name: str,
    anchor_profiles: list[int],
    local_radius_km: float = 150.0,
    local_days: int = 30,
    highlight_radius_km: float = 100.0,
    highlight_days: int = 15,
    highlight_threshold: float = 35.0,
    peak_threshold: float = 20.0,
    ts_depth_range: tuple[float, float] = (100.0, 1000.0),
) -> None:
    """Export the example casts and nearby reference profiles."""
    region_slug = _current_region_key()
    cfg = DetectionConfig()
    tag = _format_detection_value(float(peak_threshold))
    queue = _scv_matched_queue_display(pd.read_parquet(_scv_matched_queue_path(region_slug)))
    anchor_rows = queue[queue['is_scv'].astype(bool)].set_index('profile_number')
    missing = sorted(set(int(pn) for pn in anchor_profiles) - set(anchor_rows.index.astype(int)))
    if missing:
        raise ValueError(f'Profiles {missing} are not SCV anchors of the matched queue.')
    tolerance = float(_scv_matched_control_config()['core_anomaly_tolerance_m'])
    anchors = _scv_queue_profile_columns(queue[queue['profile_number'].isin([int(pn) for pn in anchor_profiles])])
    lens = _scv_anchor_lens_records(anchor_profiles).set_index('anchor_profile_number')
    structure = _load_scv_core_oxygen_structure(region_slug).set_index('profile_number')['oxygen_structure']
    contrast = pd.read_parquet(cfg.output_dir('scv_core_oxygen_contrast', region_slug)
                               / 'scv_core_oxygen_contrast_sets.parquet').set_index('anchor_profile_number')
    lookups, _ = _do_threshold_anomaly_lookup(
        [float(highlight_threshold)], start_year=2002, end_year=2023,
        anomaly_min_depth=float(cfg.anomaly_min_depth), region_slug=region_slug,
    )
    strong = lookups[float(highlight_threshold)]
    grid = np.arange(0.0, float(cfg.anomaly_max_depth) + 2.5, 5.0)

    def at_depth(col: dict, var: str, depth: float) -> float:
        return float(np.interp(depth, col['depth'], col[var], left=np.nan, right=np.nan))

    cases, locals_, bands, columns = [], [], [], {}
    for anchor_pn in anchor_profiles:
        row = anchor_rows.loc[int(anchor_pn)]
        col = anchors[int(anchor_pn)]
        record = lens.loc[int(anchor_pn)]
        formal = contrast.loc[int(anchor_pn)]
        core = float(row['anchor_core_depth_m'])
        peak = float(row[f'delta_do_peak_depth_m_{tag}'])
        local, local_columns = _scv_case_local_profiles(int(anchor_pn), row, float(local_radius_km), int(local_days))
        columns.update(local_columns)
        local['strong_peak_depth_m'] = local['profile_number'].map(strong['depth'])
        local['highlighted'] = (local['strong_peak_depth_m'].sub(core).abs() <= tolerance) \
            & (local['distance_km'] <= float(highlight_radius_km)) \
            & (local['days_from_anchor'].abs() <= int(highlight_days))
        local['do_on_core_isopycnal'] = [
            _profile_value_on_isopycnal(local_columns[int(pn)]['sigma0'], local_columns[int(pn)]['do'],
                                        float(formal['sigma0_core']))
            for pn in local['profile_number']
        ]
        band = _depth_oxygen_band(local_columns, grid)
        on_core = local['do_on_core_isopycnal'].dropna()
        position = ('within' if record['lens_top_depth_m'] <= peak <= record['lens_bottom_depth_m']
                    else 'above' if peak < record['lens_top_depth_m'] else 'below')
        cases.append({
            'anchor_profile_number': int(anchor_pn), 'platform_number': int(row['platform_number']),
            'date': row['date'], 'lon': float(row['lon']), 'lat': float(row['lat']), 'type': row['type'],
            'region': row['region'], 'oxygen_structure': structure.loc[int(anchor_pn)], 'core_depth_m': core,
            'lens_top_depth_m': float(record['lens_top_depth_m']),
            'lens_bottom_depth_m': float(record['lens_bottom_depth_m']),
            'peak_depth_m': peak, 'peak_delta_do': float(row[f'delta_do_value_{tag}']), 'peak_position': position,
            'peak_do': at_depth(col, 'do', peak), 'peak_salinity': at_depth(col, 'salinity', peak),
            'peak_theta': at_depth(col, 'theta', peak), 'do_anchor_core_depth': at_depth(col, 'do', core),
            'salinity_anchor_core_depth': at_depth(col, 'salinity', core),
            'theta_anchor_core_depth': at_depth(col, 'theta', core),
            'n_local': len(local), 'n_local_floats': local['platform_number'].nunique(),
            'n_highlighted': int(local['highlighted'].sum()),
            'n_highlighted_floats': local.loc[local['highlighted'], 'platform_number'].nunique(),
            'sigma0_core': float(formal['sigma0_core']), 'do_anchor_isopycnal': float(formal['do_anchor_isopycnal']),
            'do_controls_isopycnal': float(formal['do_controls_isopycnal']),
            'do_contrast_isopycnal': float(formal['do_contrast_isopycnal']),
            'n_local_on_core_isopycnal': len(on_core), 'do_local_median_isopycnal': on_core.median(),
            'do_local_p10_isopycnal': np.percentile(on_core, 10), 'do_local_p90_isopycnal': np.percentile(on_core, 90),
        })
        locals_.append(local.assign(anchor_profile_number=int(anchor_pn)))
        bands.append(band.assign(anchor_profile_number=int(anchor_pn)))
    case_summary = pd.DataFrame(cases)
    local_profiles = pd.concat(locals_, ignore_index=True)
    local_band = pd.concat(bands, ignore_index=True)

    windows = []
    for anchor_pn in anchor_profiles:
        local = local_profiles[local_profiles['anchor_profile_number'] == int(anchor_pn)]
        own = anchors[int(anchor_pn)]
        segments = [own] + [columns[int(pn)] for pn in local['profile_number']]
        values = {var: np.concatenate([col[var][(col['depth'] >= ts_depth_range[0]) & (col['depth'] <= ts_depth_range[1])]
                                       for col in segments]) for var in ('salinity', 'theta')}
        keep = (own['depth'] >= ts_depth_range[0]) & (own['depth'] <= ts_depth_range[1])
        s_low, s_high = np.nanpercentile(values['salinity'], [0.5, 99.5])
        t_low, t_high = np.nanpercentile(values['theta'], [0.5, 99.5])
        windows.append((min(s_low, np.nanmin(own['salinity'][keep])) - 0.05,
                        max(s_high, np.nanmax(own['salinity'][keep])) + 0.05,
                        min(t_low, np.nanmin(own['theta'][keep])) - 0.5,
                        max(t_high, np.nanmax(own['theta'][keep])) + 0.5))
    s_span = np.ceil(max(w[1] - w[0] for w in windows) * 10) / 10
    t_span = np.ceil(max(w[3] - w[2] for w in windows))
    ts_windows = pd.DataFrame([{
        'anchor_profile_number': int(pn), 'salinity_low': (w[0] + w[1] - s_span) / 2,
        'salinity_high': (w[0] + w[1] + s_span) / 2, 'theta_low': (w[2] + w[3] - t_span) / 2,
        'theta_high': (w[2] + w[3] + t_span) / 2,
    } for pn, w in zip(anchor_profiles, windows)])

    sources = {'case_summary': case_summary, 'local_profiles': local_profiles, 'local_oxygen_band': local_band,
               'ts_windows': ts_windows}
    _journal_write_sources(cfg.output_dir('plot_scv_case_local_context', region_slug) / name, sources)


def _scv_case_style(case: pd.Series) -> tuple[str, str, str, str]:
    colors = _JOURNAL_COLORS
    if case['type'] == 'minty':
        return colors['minty'], colors['minty_light'], colors['minty'], 'Minty'
    if case['oxygen_structure'] in _SPICY_STRUCTURE_STYLE:
        label, key = _SPICY_STRUCTURE_STYLE[case['oxygen_structure']]
        return colors[key], colors[f'{key}_light'], colors.get(f'{key}_dark', colors[key]), label
    return colors['spicy'], colors['lens'], colors['spicy'], 'Other spicy SCVs'


_LETTER_CASE_TITLES = {
    150034: 'Kuroshio Extension',
    241076: 'W. subtropical N. Atlantic',
    29515: 'Kuroshio Extension',
    73857: 'Off Peru–Chile',
}


def _letter_case_legend(cell, cases: pd.DataFrame, *, ts: bool = False) -> None:
    colors = _JOURNAL_COLORS
    lens = tuple(Patch(facecolor=_scv_case_style(row)[1], alpha=.7, edgecolor='none')
                 for _, row in cases.iterrows())
    local = (Patch(facecolor=colors['grid'], edgecolor='none'), Line2D([], [], color=colors['neutral'], lw=.9))
    handles = [
        Line2D([], [], color=colors['ink'], lw=1.5),
        Line2D([], [], color=colors['ink'], lw=.6, alpha=.5),
        local, lens,
        Line2D([], [], ls='none', marker='D', ms=5.6, mfc='white', mec=colors['ink']),
        Line2D([], [], ls='none', marker='o', ms=3.2, mfc=colors['ink'], mec='white'),
    ]
    names = ['SCV anchor', 'Highlighted local profiles', 'Local reference', 'Lens extent',
             'Catalog lens core', 'Anchor oxygen peak']
    if ts:
        handles[2] = Line2D([], [], ls='none', marker='o', ms=2, mfc=colors['neutral'], mec='none', alpha=.5)
        handles[3] = Line2D([], [], color=colors['ink'], lw=2.6, alpha=.35)
        names[2:4] = ['Local profiles', 'Anchor within lens']
    cell.legend(handles=handles, labels=names, loc='center', ncol=3, fontsize=6.5,
                handler_map={lens: HandlerTuple(ndivide=None, pad=0)}, columnspacing=1.5)


def _letter_case_markers(ax, *, oxygen: bool) -> None:
    for line in ax.lines:
        if line.get_marker() == 'D':
            line.set_markersize(5.6)
            if oxygen:
                line.set_zorder(6)
        elif line.get_marker() == 'o':
            line.set_markersize(3.2)
            if oxygen:
                line.set_zorder(8)


def _draw_letter_core_cases(sets: pd.DataFrame, summary: pd.DataFrame, highlights, cases: pd.DataFrame,
                            local: pd.DataFrame, band: pd.DataFrame, columns: dict):
    fig, cells = _journal_panel_grid([(2.40, 1), (.24, 1), (2.50, 2), (2.65, 2), (.42, 1)])
    seed = int(_scv_matched_control_config()['random_seed'])
    rng = np.random.default_rng(_stable_analysis_seed(seed, 'scv_core_decomposition_jitter'))
    _draw_core_oxygen_decomposition_panel(cells[0], sets, summary, rng, highlights)
    ax = cells[0].axes[0]
    ax.yaxis.labelpad = 1
    rect = ax.get_position()
    rect.y0 = .40 / 2.40
    ax.set_position(rect)
    for text in ax.texts:
        if text.get_text() in ('Minty', 'Spicy'):
            text.set_text(text.get_text() + ' SCVs')
            text.set_y(-.12)
    _journal_panel_label(cells[0], '(a)')
    handles = _letter_type_handles(highlights)
    for center, keys, size in ((1.15, handles[:1], 6.6), (5.05, handles[1:], 6.3)):
        x = (.62 + (center + .6) / 7.4 * (7 - .62 - .08)) / 7
        cells[1].legend(handles=keys, loc='center', bbox_to_anchor=(x, .5), ncol=len(keys), fontsize=size,
                        columnspacing=.8, handlelength=1.2, handletextpad=.35, borderpad=0, borderaxespad=0)

    for index, (cell, (_, case), letter) in enumerate(zip(cells[2:6], cases.iterrows(), 'bcde')):
        anchor = int(case.anchor_profile_number)
        title = _LETTER_CASE_TITLES[anchor]
        neighbors = local.loc[local.anchor_profile_number.eq(anchor)]
        reference = band.loc[band.anchor_profile_number.eq(anchor)]
        name = _scv_case_style(case)[3].removesuffix(' SCVs')
        _draw_scv_case_local_oxygen_panel(cell, case, columns[anchor], neighbors, columns, reference,
                                          (0, 300), (name, title))
        ax = cell.axes[0]
        if index < 2:
            ax.set_xlabel('')
            rect = ax.get_position()
            rect.y0 = .27 / 2.5
            ax.set_position(rect)
        if index % 2:
            ax.set_ylabel('')
        _letter_case_markers(ax, oxygen=True)
        _journal_panel_label(cell, f'({letter})')
    _letter_case_legend(cells[-1], cases)
    return fig


def _draw_letter_case_ts(cases: pd.DataFrame, local: pd.DataFrame, windows: pd.DataFrame, columns: dict):
    fig, cells = _journal_panel_grid([(2.64, 2), (2.64, 2), (.42, 1)])
    for cell, (_, case), letter in zip(cells, cases.iterrows(), 'abcd'):
        anchor = int(case.anchor_profile_number)
        title = _LETTER_CASE_TITLES[anchor]
        window = windows.loc[anchor]
        neighbors = local.loc[local.anchor_profile_number.eq(anchor)]
        _draw_scv_case_local_ts_panel(cell, case, columns[anchor], neighbors, columns, (100, 1000),
                                     (window.salinity_low, window.salinity_high), (window.theta_low, window.theta_high))
        color, name = _scv_case_style(case)[2:]
        width, height = _inch_size(cell)
        cell.text(.36 / width, 1 - .05 / height, f"{name.removesuffix(' SCVs')} · {title}", ha='left', va='top',
                  fontsize=7.5, color=color, fontweight='bold')
        _letter_case_markers(cell.axes[0], oxygen=False)
        _journal_panel_label(cell, f'({letter})')
    _letter_case_legend(cells[-1], cases, ts=True)
    return fig
