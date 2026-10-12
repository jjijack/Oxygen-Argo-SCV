"""Argo Letter figures and tables."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.text import Text
import numpy as np
import pandas as pd


def plot_argo_letter_figures(output_dir: str | Path | None = None, show_fig: bool = False,
                             *, save_sources: bool = False) -> dict[str, str]:
    """Render the manuscript and supporting figures from their source tables."""

    from oxygen.argo.figures.journal import _journal_rc, _journal_save, _journal_write_sources
    from oxygen.argo.figures.occurrence import (
        _draw_letter_eke,
        _draw_letter_occurrence,
        _mean_eke_display,
        plot_argo_do_occurrence_maps,
    )
    from oxygen.argo.figures.polarity import plot_argo_do_meta_association_details
    from oxygen.argo.figures.scv_cases import _LETTER_CASE_TITLES, _draw_letter_case_ts, _draw_letter_core_cases
    from oxygen.argo.figures.watermass import (
        _core_analog_comparisons,
        _draw_letter_analog_map,
        _draw_letter_watermass_details,
        _load_scv_core_oxygen_structure,
        _spicy_structure_groups,
    )
    from oxygen.argo.scv.effects import _scv_queue_profile_columns
    from oxygen.core.detection import DetectionConfig
    from oxygen.core.region import _current_region_key

    if _current_region_key() != 'global_ocean':
        raise ValueError("Select the global region with switch_region('global') before plotting the Argo Letter.")
    outputs = DetectionConfig().output_dir('', 'global_ocean')
    target = Path(output_dir) if output_dir is not None else outputs / 'assemble_argo_paper_package' / 'figures'
    core = outputs / 'scv_core_oxygen_contrast'
    sets = pd.read_parquet(core / 'scv_core_oxygen_contrast_sets.parquet')
    summary = pd.read_parquet(core / 'scv_core_oxygen_contrast_summary.parquet')
    structure = _load_scv_core_oxygen_structure('global_ocean')
    highlights = _spicy_structure_groups(structure.loc[structure.type.eq('spicy')])
    analog = pd.read_parquet(outputs / 'scv_isopycnal_analog/scv_isopycnal_analog_sets.parquet')
    analog = _core_analog_comparisons(analog, sets)
    contrasts = ['observed_do_contrast', 'expected_o2_contrast', 'observed_aou_contrast', 'expected_aou_contrast']
    analog = analog.loc[np.isfinite(analog[contrasts]).all(axis=1)]
    surface = outputs / 'scv_surface_matches'
    with np.load(surface / 'scv_surface_match_fields.npz') as data:
        fields = dict(data)
    cores = pd.read_parquet(surface / 'scv_surface_match_cores.parquet')
    case_dir = outputs / 'plot_scv_case_local_context/ke_atlantic_peru_chile'
    cases = pd.read_csv(case_dir / 'case_summary.csv').set_index('anchor_profile_number').loc[
        list(_LETTER_CASE_TITLES)].reset_index()
    local = pd.read_csv(case_dir / 'local_profiles.csv')
    band = pd.read_csv(case_dir / 'local_oxygen_band.csv')
    windows = pd.read_csv(case_dir / 'ts_windows.csv', index_col='anchor_profile_number')
    profiles = pd.concat([cases[['anchor_profile_number', 'date']].rename(columns={'anchor_profile_number': 'profile_number'}),
                          local[['profile_number', 'date']]], ignore_index=True).drop_duplicates('profile_number')
    profiles['year'] = pd.to_datetime(profiles.date).dt.year
    columns = _scv_queue_profile_columns(profiles)
    eke = _mean_eke_display(80)
    renderers = {
        'Fig1': (_draw_letter_occurrence, (outputs, eke)),
        'Fig2': (_draw_letter_core_cases, (sets, summary, highlights, cases, local, band, columns)),
        'Fig3': (_draw_letter_analog_map, (analog, fields, cores, highlights)),
        'FigS2': (_draw_letter_eke, (outputs,)),
        'FigS4': (_draw_letter_case_ts, (cases, local, windows, columns)),
        'FigS5': (_draw_letter_watermass_details, (outputs, analog, cores, highlights)),
    }
    figures = {}
    with plt.rc_context(_journal_rc()):
        for name in ('Fig1', 'Fig2', 'Fig3', 'FigS1', 'FigS2', 'FigS3', 'FigS4', 'FigS5'):
            if name == 'FigS1':
                result = plot_argo_do_occurrence_maps(output_dir=target, show_fig=show_fig, save_data=False)
                figures[name] = str(Path(result['figure_path']).replace(target / f'{name}.png'))
                if save_sources:
                    _journal_write_sources(outputs / 'plot_argo_do_occurrence_maps', result['sources'])
            elif name == 'FigS3':
                result = plot_argo_do_meta_association_details(output_dir=target, show_fig=show_fig, save_data=False)
                figures[name] = str(Path(result['figure_path']).replace(target / f'{name}.png'))
                if save_sources:
                    _journal_write_sources(outputs / 'plot_argo_do_meta_association_details', result['sources'])
            else:
                draw, args = renderers[name]
                fig = draw(*args)
                fig.canvas.draw()
                for text in fig.findobj(Text):
                    if text.get_visible() and text.get_text() and text.get_fontsize() < 6.3:
                        text.set_fontsize(6.3)
                figures[name] = _journal_save(fig, target, name, show_fig, True)
    return figures
