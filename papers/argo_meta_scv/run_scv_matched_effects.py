#!/usr/bin/env python
"""Compute matched effects from an allocated cohort in its original sampling order."""

import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from oxygen.argo.scv.effects import (
    _restore_bootstrap_input_order,
    _scv_matched_queue_path,
    _summarize_scv_matched_queue,
)
from oxygen.core.region import switch_region


def run(cohort, overwrite=False):
    switch_region('global')
    queue = _restore_bootstrap_input_order(pd.read_parquet(cohort))
    output = _scv_matched_queue_path().parent
    output.mkdir(exist_ok=True, parents=True)
    summary = _summarize_scv_matched_queue(
        queue, 'primary_metadata_supported', scopes=('Global', 'Global excluding KE', 'KE'))
    tables = {
        'qualified_analysis_queue': queue.sort_values(['match_set_id', 'is_scv'], ascending=[True, False]),
        'scv_matched_effects': summary.sort_values(['queue', 'outcome', 'scope', 'threshold_umol_kg']),
    }
    for name in tables:
        for ext in ('.parquet', '.csv'):
            destination = output / (name + ext)
            if destination.exists() and not overwrite:
                raise FileExistsError(f'{destination} already exists. Use --overwrite to replace it.')
    for name, frame in tables.items():
        frame.to_parquet(output / f'{name}.parquet', index=False)
        frame.to_csv(output / f'{name}.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', type=Path, required=True)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    run(args.cohort, args.overwrite)
