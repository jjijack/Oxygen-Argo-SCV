"""Shared figure styles and panel geometry."""

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import gsw
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.legend_handler import HandlerPatch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, NullLocator
import numpy as np
import pandas as pd

from oxygen.core.config import _PROC_CFG
from oxygen.core.detection import _format_detection_value


_plot = _PROC_CFG['plot']
_THRESHOLD_MARKERS = _plot['threshold_markers']
_JOURNAL_COLORS = _plot['journal_colors']
_JOURNAL_OCCURRENCE_BINS = _plot['journal_occurrence_bins']
_JOURNAL_OCCURRENCE_COLORS = _plot['journal_occurrence_colors']

_JOURNAL_UNIT = 'μmol kg$^{-1}$'

_JOURNAL_FULL_WIDTH_IN = 7.0

_JOURNAL_EKE_HATCH = '//'


def _journal_rc() -> dict:
    ink = _JOURNAL_COLORS['ink']
    return {
        'font.family': ['Liberation Sans', 'DejaVu Sans'],
        'font.size': 7.5, 'axes.labelsize': 7.5, 'axes.titlesize': 7.5,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 6.5,
        'axes.edgecolor': ink, 'axes.labelcolor': ink, 'xtick.color': ink, 'ytick.color': ink, 'text.color': ink,
        'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
        'xtick.minor.width': 0.5, 'ytick.minor.width': 0.5,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5,
        'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
        'savefig.dpi': 400, 'figure.dpi': 100, 'mathtext.default': 'regular', 'hatch.linewidth': 0.3,
    }


def _inch_size(fig) -> tuple[float, float]:
    return fig.bbox.width / fig.figure.dpi, fig.bbox.height / fig.figure.dpi


def _inch_rect(fig, left: float, bottom: float, right: float | None = None, top: float | None = None,
               width: float | None = None, height: float | None = None) -> list[float]:
    w, h = _inch_size(fig)
    ww = width if width is not None else w - left - right
    hh = height if height is not None else h - bottom - top
    return [left / w, bottom / h, ww / w, hh / h]


def _inch_axes(fig, *args, projection=None, **kwargs):
    rect = _inch_rect(fig, *args, **kwargs)
    return fig.add_axes(rect, projection=projection) if projection is not None else fig.add_axes(rect)


def _inch_point(fig, x: float, y: float) -> tuple[float, float]:
    w, h = _inch_size(fig)
    return x / w, y / h


def _journal_panel_label(fig, text: str) -> None:
    w, h = _inch_size(fig)
    fig.text(0.03 / w, 1 - 0.03 / h, text, ha='left', va='top', fontsize=9, fontweight='bold')


def _journal_light_grid(ax, axis: str = 'y') -> None:
    ax.grid(axis=axis, color=_JOURNAL_COLORS['grid'], linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


def _journal_threshold_style(threshold: float) -> tuple[str, str]:
    key = f'DO{_format_detection_value(float(threshold))}'
    return _JOURNAL_COLORS[key], _THRESHOLD_MARKERS[key]


def _journal_map_axes(fig, rect, central_longitude: float = 180.0):
    ax = fig.add_axes(rect, projection=ccrs.Robinson(central_longitude=central_longitude))
    ax.set_global()
    ax.spines['geo'].set_linewidth(0.5)
    ax.spines['geo'].set_edgecolor(_JOURNAL_COLORS['muted'])
    return ax


def _journal_add_land(ax, scale: str = '110m', zorder: float = 3) -> None:
    land = cfeature.NaturalEarthFeature('physical', 'land', scale)
    ax.add_feature(land, facecolor=_JOURNAL_COLORS['land'], edgecolor='none', zorder=zorder)


def _box_outline(lon0: float, lon1: float, lat0: float, lat1: float, n: int = 60) -> tuple[np.ndarray, np.ndarray]:
    lons = np.concatenate([np.linspace(lon0, lon1, n), np.full(n, lon1), np.linspace(lon1, lon0, n), np.full(n, lon0)])
    lats = np.concatenate([np.full(n, lat0), np.linspace(lat0, lat1, n), np.full(n, lat1), np.linspace(lat1, lat0, n)])
    return lons, lats


def _grid_to_lon360(lon_edges: np.ndarray, *grids: np.ndarray) -> tuple[np.ndarray, ...]:
    """Shift cell edges and values together for Pacific-centered maps."""
    left = np.mod(np.asarray(lon_edges[:-1], dtype=float), 360.0)
    order = np.argsort(left)
    step = float(lon_edges[1] - lon_edges[0])
    return (np.r_[left[order], left[order][-1] + step], *[np.asarray(g)[:, order] for g in grids])


def _journal_occurrence_mesh(ax, lon_edges: np.ndarray, lat_edges: np.ndarray, count: np.ndarray,
                             positive: np.ndarray, min_profiles: int):
    shown = count >= min_profiles
    rate = np.where(shown & (positive > 0), positive / np.where(count > 0, count, 1), np.nan)
    zero = np.where(shown & (positive == 0), 1.0, np.nan)
    sparse = np.where(~shown, 1.0, np.nan)
    pc = ccrs.PlateCarree()
    ax.pcolormesh(lon_edges, lat_edges, sparse, cmap=ListedColormap([_JOURNAL_COLORS['sparse']]), transform=pc,
                  zorder=1)
    ax.pcolormesh(lon_edges, lat_edges, zero, cmap=ListedColormap([_JOURNAL_COLORS['zero']]), transform=pc,
                  zorder=1)
    cmap = ListedColormap(_JOURNAL_OCCURRENCE_COLORS)
    return ax.pcolormesh(lon_edges, lat_edges, rate, cmap=cmap, norm=BoundaryNorm(_JOURNAL_OCCURRENCE_BINS, cmap.N),
                         transform=pc, zorder=1)


def _journal_occurrence_colorbar(fig, mesh, cax, label: str) -> None:
    cb = fig.colorbar(mesh, cax=cax, orientation='horizontal', ticks=_JOURNAL_OCCURRENCE_BINS)
    cb.ax.set_xticklabels([f'{100 * value:g}' for value in _JOURNAL_OCCURRENCE_BINS])
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(length=2, labelsize=6.5)
    cb.set_label(label, fontsize=6.8, labelpad=2)


def _journal_occurrence_handles(threshold: float, min_profiles: int) -> list:
    tag = _format_detection_value(float(threshold))
    return [
        Patch(facecolor=_JOURNAL_COLORS['zero'], edgecolor=_JOURNAL_COLORS['light'], lw=0.4,
              label=f'0% ΔDO{tag} occurrence'),
        Patch(facecolor=_JOURNAL_COLORS['sparse'], edgecolor='none',
              label=f'<{min_profiles} profiles'),
    ]


class _JournalHatchSwatch(HandlerPatch):
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        color = orig_handle.get_edgecolor()

        spacing = 72.0 / (6 * _JOURNAL_EKE_HATCH.count('/'))
        x0, y0 = -xdescent, -ydescent
        c_mid = x0 - y0 + 0.5 * (width - height) + 0.7
        artists = []
        for k in range(-3, 3):
            c = c_mid + (k + 0.5) * spacing
            xa, xb = max(x0, y0 + c), min(x0 + width, y0 + height + c)
            if xb - xa > 1.5:
                artists.append(Line2D([xa, xb], [xa - c, xb - c], color=color, lw=plt.rcParams['hatch.linewidth'],
                                      solid_capstyle='butt', transform=trans))
        artists.append(Rectangle((x0, y0), width, height, facecolor='none', edgecolor=color,
                                 lw=orig_handle.get_linewidth(), transform=trans))
        return artists


def _journal_eke_hatch(ax, eke: dict, zorder: float = 6.5, *, color=None) -> None:
    with plt.rc_context({'hatch.color': _JOURNAL_COLORS['muted'] if color is None else color}):
        ax.contourf(eke['lon'], eke['lat'], eke['eke'], levels=[eke['level'], np.inf], colors='none',
                    hatches=[_JOURNAL_EKE_HATCH], transform=ccrs.PlateCarree(), zorder=zorder)


def _journal_eke_hatch_legend(label: str, lw: float) -> tuple[Patch, dict]:
    handle = Patch(facecolor='none', edgecolor=_JOURNAL_COLORS['muted'], lw=lw, label=label)
    return handle, {handle: _JournalHatchSwatch()}


def _journal_log_axis(axis, ticks) -> None:
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda value, _pos: f'{value:g}'))
    axis.set_minor_locator(NullLocator())


def _journal_panel_grid(rows: list[tuple[float, int | tuple[float, ...]]]):
    fig = plt.figure(figsize=(_JOURNAL_FULL_WIDTH_IN, sum(height for height, _ in rows)))
    row_figs = np.atleast_1d(fig.subfigures(len(rows), 1, height_ratios=[height for height, _ in rows], hspace=0))
    cells = []
    for row_fig, (_, panels) in zip(row_figs, rows):
        widths = [1.0] * panels if isinstance(panels, int) else list(panels)
        cells.extend(np.atleast_1d(row_fig.subfigures(1, len(widths), width_ratios=widths, wspace=0))
                     if len(widths) > 1 else [row_fig])
    return fig, cells


def _journal_save(fig, out_dir: Path, stem: str, show_fig: bool, save_fig: bool) -> str | None:
    path = None
    if save_fig:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f'{stem}.png'
        fig.savefig(path)
        print(f'[*] Figure saved to {path}')
    if show_fig:
        plt.show()
    plt.close(fig)
    return str(path) if path is not None else None


def _journal_write_sources(out_dir: Path, sources: dict[str, pd.DataFrame]) -> None:
    """Save tabular source values for each panel."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in sources.items():
        frame.to_csv(out_dir / f'{name}.csv', index=False)


def _journal_ts_axes(ax, lon: float, lat: float, s_lim: tuple[float, float] = (33.6, 34.9),
                     t_lim: tuple[float, float] = (3.0, 19.0), sigma_lim: tuple[float, float] = (24.8, 27.4),
                     label_frac: float = 0.83) -> None:
    s_span = s_lim[1] - s_lim[0]
    s_grid, t_grid = np.meshgrid(np.linspace(s_lim[0] - 0.05, s_lim[1] + 0.05, 120),
                                 np.linspace(t_lim[0] - 0.5, t_lim[1] + 1.5, 120))
    sa = gsw.SA_from_SP(s_grid, 0.0, lon, lat)
    sigma = gsw.sigma0(sa, gsw.CT_from_pt(sa, t_grid))
    cs = ax.contour(s_grid, t_grid, sigma, levels=np.round(np.arange(sigma_lim[0], sigma_lim[1] + 0.01, 0.4), 1),
                    colors=_JOURNAL_COLORS['light'], linewidths=0.5, zorder=0)
    label_s = s_lim[0] + label_frac * s_span
    positions = []
    for segments in cs.allsegs:
        points = np.vstack(segments) if segments else np.empty((0, 2))
        points = points[(np.abs(points[:, 0] - label_s) < 0.1 * s_span)
                        & (points[:, 1] > t_lim[0] + 0.5) & (points[:, 1] < t_lim[1] - 0.5)]
        if len(points):
            positions.append(tuple(points[np.argmin(np.abs(points[:, 0] - label_s))]))
    ax.clabel(cs, fmt='%.1f', fontsize=6, inline_spacing=1, manual=positions)
    ax.set_xlim(*s_lim)
    ax.set_ylim(*t_lim)
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.set_xlabel('Salinity')
    ax.set_ylabel('Potential temperature (°C)')


def _unicode_signed(value: float, digits: int) -> str:
    return f'{value:+.{digits}f}'.replace('-', '−')


def _journal_log2_limits(values: np.ndarray) -> tuple[tuple[float, float], list[float]]:
    values = np.asarray(values, dtype=np.float64).ravel()
    values = values[np.isfinite(values) & (values > 0)]
    low = 2.0 ** np.floor(np.log2(values.min() / 1.1))
    high = 2.0 ** np.ceil(np.log2(values.max() * 1.1))
    return (low, high), list(2.0 ** np.arange(np.log2(low), np.log2(high) + 0.5))


def _journal_radius_axes(fig, radii: np.ndarray, radius_factor: float, ylim: tuple[float, float], ticks: list[float],
                         ylabel: str):
    colors = _JOURNAL_COLORS
    ax = _inch_axes(fig, 0.55, 0.58, 0.1, 0.42)
    ax.axvspan(radius_factor - 0.04, radius_factor + 0.04, color=colors['band'], lw=0, zorder=0)
    ax.axhline(1.0, color=colors['muted'], lw=0.6, zorder=1)
    ax.set_yscale('log')
    ax.set_ylim(*ylim)
    _journal_log_axis(ax.yaxis, ticks)
    ax.set_xticks(radii, [f'{value:g}' for value in radii])
    ax.set_xlim(radii[0] - 0.12, radii[-1] + 0.08)
    ax.set_xlabel('Association radius (META radii)')
    ax.set_ylabel(ylabel)
    _journal_light_grid(ax, 'y')
    return ax


def _journal_facet_axes(fig, n: int, top: float, bottom: float, left: float = 0.55, right: float = 0.1,
                        gap: float = 0.18) -> list:
    w, h = _inch_size(fig)
    width = (w - left - right - gap * (n - 1)) / n
    axes = [fig.add_axes(_inch_rect(fig, left + k * (width + gap), bottom, width=width, height=h - top - bottom))
            for k in range(n)]
    for ax in axes[1:]:
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y', left=False, labelleft=False)
    return axes


def _draw_interval_beyond_axis(ax, x: float, lo: float, hi: float, limits: tuple[float, float], color: str) -> None:
    """Mark an interval that extends beyond the plotted range."""
    low, high = limits
    ink = _JOURNAL_COLORS['ink']
    arrow = dict(arrowstyle='->', color=color, lw=0.85, shrinkA=0, shrinkB=0, mutation_scale=7)
    ax.vlines(x, max(lo, low), min(hi, high), color=color, lw=1.0, zorder=2)
    if lo >= low:
        ax.hlines(lo, x - 0.035, x + 0.035, color=color, lw=0.8, zorder=2)
    else:
        ax.annotate('', xy=(x, low), xytext=(x, low * 1.55), arrowprops=arrow)
        ax.annotate('0' if lo == 0 else f'{lo:.2g}', (x, low), xytext=(5, 2), textcoords='offset points',
                    fontsize=6.5, ha='left', va='bottom', color=ink)
    if hi <= high:
        ax.hlines(hi, x - 0.035, x + 0.035, color=color, lw=0.8, zorder=2)
    else:
        ax.annotate('', xy=(x, high), xytext=(x, high / 1.6), arrowprops=arrow)
        ax.annotate('∞' if np.isposinf(hi) else f'{hi:.3g}', (x, high), xytext=(3, -1), textcoords='offset points',
                    fontsize=7, ha='left', va='top', color=ink)
