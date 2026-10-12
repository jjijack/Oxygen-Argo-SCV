#!/usr/bin/env python
"""Collect figures, source tables and Data S1 in the paper package."""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from oxygen import api

REGION = 'global_ocean'
REVIEWED_LAYOUT_DIR = 'assemble_argo_paper_package'
REVIEWED_FIGURES = ('Fig1', 'Fig2', 'Fig3', 'FigS1', 'FigS2', 'FigS3', 'FigS4', 'FigS5')
FIGURE_SOURCES = {
    'fig1a_delta_do_construction.csv': 'plot_argo_do_occurrence_overview/delta_do_construction.csv',
    'fig1a_delta_do_construction_levels.csv': 'plot_argo_do_occurrence_overview/delta_do_construction_levels.csv',
    'fig1b_occurrence_grid.csv': 'plot_argo_do_occurrence_overview/occurrence_grid.csv',
    'fig1b_point_positions.csv': 'plot_argo_do_occurrence_overview/point_positions.csv',
    'fig1c_relative_occurrence.csv': 'plot_argo_do_occurrence_by_eddy_setting/relative_occurrence.csv',
    'fig1d_matched_occurrence.csv': 'plot_argo_do_occurrence_by_eddy_setting/matched_occurrence.csv',
    'fig2a_core_decomposition.csv': 'plot_scv_core_watermass/core_decomposition.csv',
    'fig2a_core_decomposition_summary.csv': 'plot_scv_core_watermass/core_decomposition_summary.csv',
    'fig2a_spicy_oxygen_structure.csv': 'plot_scv_core_watermass/spicy_oxygen_structure.csv',
    'fig2bcde_case_summary.csv': 'plot_scv_case_local_context/ke_atlantic_peru_chile/case_summary.csv',
    'fig2bcde_local_oxygen_band.csv': 'plot_scv_case_local_context/ke_atlantic_peru_chile/local_oxygen_band.csv',
    'fig2bcde_local_profiles.csv': 'plot_scv_case_local_context/ke_atlantic_peru_chile/local_profiles.csv',
    'fig3a_observed_vs_expected.csv': 'plot_scv_core_watermass/observed_vs_expected.csv',
    'fig3b_scv_cores.csv': 'plot_scv_core_watermass/scv_cores.csv',
    'fig3b_surface_match_grid.csv': 'plot_scv_core_watermass/surface_match_grid.csv',
    'figS1_eke_percentile_level.csv': 'plot_argo_do_occurrence_maps/eke_percentile_level.csv',
    'figS1_occurrence_grid_by_threshold.csv': 'plot_argo_do_occurrence_maps/occurrence_grid_by_threshold.csv',
    'figS2a_eke_bins.csv': 'plot_argo_do_occurrence_overview/eke_bins.csv',
    'figS2b_ratio_distribution.csv': 'plot_argo_local_eke_association/ratio_distribution.csv',
    'figS2c_local_eke_effects.csv': 'plot_argo_local_eke_association/local_eke_effects.csv',
    'figS3acd_polarity_radius.csv': 'plot_argo_do_meta_association_details/polarity_radius.csv',
    'figS3b_all_eddies_radius.csv': 'plot_argo_do_meta_association_details/all_eddies_radius.csv',
    'figS4_ts_windows.csv': 'plot_scv_case_local_context/ke_atlantic_peru_chile/ts_windows.csv',
    'figS5b_analog_variants.csv': 'plot_scv_watermass_details/analog_variants.csv',
    'source_regional_share.csv': 'plot_argo_do_annual_sampling/regional_share.csv',
    'source_yearly_sampling_ke.csv': 'plot_argo_do_annual_sampling/yearly_sampling_ke.csv',
    'textS1_eke_sensitivity.csv': 'plot_argo_local_eke_association/eke_sensitivity.csv',
    'textS1_lens_background.csv': 'plot_scv_watermass_details/lens_background.csv',
}
TABLES_DIR = 'export_scv_matched_effect_tables'
TABLES = {
    'source_matching_summary.csv': 'matching_summary.csv',
    'source_bootstrap_records.csv': 'bootstrap_records.csv',
    'source_core_oxygen_contrast_full.csv': 'core_oxygen_contrast_full.csv',
    'source_regional_core_oxygen_full.csv': 'regional_core_oxygen_full.csv',
    'tableS1_matched_results.csv': 'matched_results.csv',
    'source_core_detection_records.csv': 'core_detection_records.csv',
    'source_local_eke_latitude_full.csv': 'local_eke_latitude_full.csv',
    'tableS2_local_eke_latitude.csv': 'local_eke_latitude.csv',
    'tableS3_polarity_relative_groups.csv': 'polarity_relative_groups.csv',
    'tableS4a_peak_rules.csv': 'robustness_peak_rules.csv',
    'tableS4b_common_grid_matched_results.csv': 'common_grid_matched_results.csv',
    'source_density_reference.csv': 'robustness_density_reference.csv',
    'source_positive_anchors_display.csv': 'positive_anchors.csv',
    'tableS5a_core_oxygen_contrast.csv': 'core_oxygen_contrast.csv',
    'tableS5b_core_oxygen_decomposition.csv': 'core_oxygen_decomposition.csv',
    'tableS6_regional_core_oxygen.csv': 'regional_core_oxygen.csv',
    'textS1_regional_anchor_details.csv': 'regional_anchor_details.csv',
    'textS1_polarity_odds_ratios.csv': 'polarity_odds_ratios.csv',
}
TABLES_MARKDOWN = 'matched_effect_tables.md'


DATA_S1_README = """Data S1. The {n_anchors} SCV anchors with a ΔDO20 anomaly, sampled by {n_floats} floats.
Each row represents one profile. Core and peak contrasts are anchor minus mean matched controls on the corresponding density surface.

float: WMO float identifier; date: profile observation date (YYYY-MM-DD).
lat, lon: profile position in degrees north/east; region: KE or Outside KE; type: minty or spicy.
lens_top_m, lens_bottom_m, core_m, maximum_m: positive-down depths in meters.
core_sigma0: potential density anomaly referenced to 0 dbar (kg m⁻³).
delta_do_umol_kg: the largest ΔDO in the profile’s 300–1,000 m search layer (µmol kg⁻¹).
maximum_in_lens: whether that peak lies within the catalog lens bounds (True/False).
core_oxygen_contrast_umol_kg: oxygen contrast on the core density surface (µmol kg⁻¹).
peak_oxygen_contrast_umol_kg, peak_aou_contrast_umol_kg: oxygen and AOU contrasts on the peak density surface (µmol kg⁻¹).
peak_spiciness_contrast_kg_m3: spiciness contrast on the peak density surface (kg m⁻³).
control_maximum_within_100_m: whether any matched control has a retained peak within 100 m of the anchor peak (True/False).
Blank numeric fields denote missing values. Values retain source-table precision.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--package', type=Path, default=REPO / 'paper_package',
                        help='package directory (default: paper_package at the repository root)')
    args = parser.parse_args()
    outputs = api.DetectionConfig().output_dir('', REGION)
    figures_dir, tables_dir = args.package / 'figures', args.package / 'tables'
    layout = outputs / REVIEWED_LAYOUT_DIR
    copies = [(layout / 'figures' / f'{name}.png', figures_dir / f'{name}.png')
              for name in REVIEWED_FIGURES]
    datasets_dir = args.package / 'datasets'
    copies += [(outputs / source, tables_dir / target) for target, source in FIGURE_SOURCES.items()]
    copies += [(outputs / TABLES_DIR / name, tables_dir / target) for target, name in TABLES.items()]
    copies.append((outputs / TABLES_DIR / TABLES_MARKDOWN, args.package / 'tables.md'))
    copies.append((outputs / TABLES_DIR / 'positive_anchor_records.csv',
                   datasets_dir / 'DataS1_scv_positive_anchors.csv'))

    missing = [str(source) for source, _ in copies if not source.exists()]
    if missing:
        raise FileNotFoundError('Missing plot outputs:\n  ' + '\n  '.join(missing))
    for source, target in copies:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        print(f'{source.relative_to(outputs)} -> {target.relative_to(args.package)}')
    records = pd.read_csv(datasets_dir / 'DataS1_scv_positive_anchors.csv')
    description = DATA_S1_README.format(n_anchors=len(records), n_floats=records['float'].nunique())
    (datasets_dir / 'DataS1_readme.txt').write_text(description, encoding='utf-8')


if __name__ == '__main__':
    main()
