"""Analysis entry points: ``from oxygen import api``."""

from oxygen.argo.argo_io import load_argo_data, process_argo_txt_to_yearly_parquet_dask
from oxygen.argo.cases import describe_delta_do_construction
from oxygen.argo.catalog import build_argo_profile_eligibility_table
from oxygen.argo.figures import plot_argo_letter_figures
from oxygen.argo.figures.local_eke import export_argo_local_eke_sources
from oxygen.argo.figures.occurrence import (
    export_argo_eddy_setting_sources,
    export_argo_occurrence_sources,
)
from oxygen.argo.figures.scv_cases import export_scv_case_sources
from oxygen.argo.figures.sampling import export_argo_sampling_sources
from oxygen.argo.figures.tables import export_scv_matched_effect_tables
from oxygen.argo.figures.watermass import export_scv_core_sources, export_scv_watermass_sources
from oxygen.argo.glorys import export_glorys_eke_native_dask
from oxygen.argo.local_eke import (
    build_argo_local_eke_table,
    build_glorys_surface_uv_cache,
    summarize_argo_local_eke_association,
)
from oxygen.argo.meta import (
    build_argo_meta_radius_distance_table,
    export_meta_centers,
)
from oxygen.argo.occurrence import (
    build_argo_do_occurrence_table,
    summarize_argo_do_occurrence_by_eke,
)
from oxygen.argo.polarity import calculate_argo_do_occurrence_by_polarity
from oxygen.argo.scv.effects import (
    _summarize_scv_matched_queue,
    calculate_scv_core_oxygen_contrast,
    calculate_scv_matched_level_sensitivity,
)
from oxygen.argo.scv.identity import audit_scv_profile_identity, load_scv_profile_identity
from oxygen.argo.scv.matched_control import build_scv_matched_control_cohort
from oxygen.argo.scv.oxygen_structure import calculate_scv_core_oxygen_structure
from oxygen.argo.scv.robustness import calculate_argo_peak_robustness
from oxygen.argo.scv.watermass import (
    calculate_scv_isopycnal_analog,
    calculate_scv_surface_matches,
)
from oxygen.core.config import argo_path
from oxygen.core.detection import (
    DetectionConfig,
    _format_detection_value,
    _prepare_do_profile_for_detection,
    calculate_delta_do,
)
from oxygen.core.region import switch_region

__all__ = [
    'DetectionConfig',
    'argo_path',
    'audit_scv_profile_identity',
    'build_argo_do_occurrence_table',
    'build_argo_local_eke_table',
    'build_argo_meta_radius_distance_table',
    'build_argo_profile_eligibility_table',
    'build_glorys_surface_uv_cache',
    'build_scv_matched_control_cohort',
    'calculate_argo_do_occurrence_by_polarity',
    'calculate_argo_peak_robustness',
    'calculate_delta_do',
    'calculate_scv_core_oxygen_contrast',
    'calculate_scv_core_oxygen_structure',
    'calculate_scv_isopycnal_analog',
    'calculate_scv_matched_level_sensitivity',
    'calculate_scv_surface_matches',
    'describe_delta_do_construction',
    'export_argo_eddy_setting_sources',
    'export_argo_local_eke_sources',
    'export_argo_occurrence_sources',
    'export_argo_sampling_sources',
    'export_glorys_eke_native_dask',
    'export_meta_centers',
    'export_scv_case_sources',
    'export_scv_core_sources',
    'export_scv_matched_effect_tables',
    'export_scv_watermass_sources',
    '_format_detection_value',
    'load_argo_data',
    'load_scv_profile_identity',
    'plot_argo_letter_figures',
    '_prepare_do_profile_for_detection',
    'process_argo_txt_to_yearly_parquet_dask',
    'summarize_argo_do_occurrence_by_eke',
    'summarize_argo_local_eke_association',
    '_summarize_scv_matched_queue',
    'switch_region',
]
