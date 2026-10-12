"""Annual sampling in the Kuroshio Extension."""

import numpy as np
import pandas as pd

from oxygen.argo.figures.journal import _journal_write_sources
from oxygen.argo.figures.occurrence import _regional_share_table
from oxygen.core.detection import _format_detection_value, DetectionConfig
from oxygen.core.region import _current_region_key


def _ke_yearly_sampling_table(region_year: pd.DataFrame) -> pd.DataFrame:
    region_year = region_year.assign(ke=np.where(region_year['region'].eq('KE'), 'KE box', 'Outside KE'))
    thresholds = sorted(region_year['threshold_umol_kg'].unique())
    yearly = region_year[region_year['threshold_umol_kg'] == thresholds[0]].groupby(['year', 'ke'])[
        'eligible_profiles'
    ].sum().rename('eligible').to_frame()
    for threshold in thresholds:
        tag = _format_detection_value(float(threshold))
        yearly[f'do{tag}'] = region_year[region_year['threshold_umol_kg'] == threshold].groupby(['year', 'ke'])[
            'anomaly_profiles'
        ].sum()
    return yearly[yearly['eligible'] > 0].reset_index().rename(columns={'ke': 'region'})


def export_argo_sampling_sources() -> None:
    """Export annual profile counts and regional shares of oxygen anomalies."""
    region_slug = _current_region_key()
    cfg = DetectionConfig()
    region_year = pd.read_parquet(
        cfg.output_dir('argo_do_occurrence', region_slug) / 'argo_do_occurrence_by_region_year.parquet'
    )
    _, share_table, _ = _regional_share_table(region_year)
    yearly = _ke_yearly_sampling_table(region_year)
    sources = {'regional_share': share_table, 'yearly_sampling_ke': yearly}
    _journal_write_sources(cfg.output_dir('plot_argo_do_annual_sampling', region_slug), sources)
