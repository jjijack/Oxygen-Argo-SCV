#!/usr/bin/env python
"""Run the Argo oxygen analysis with META, GLORYS and WOA23 data."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from oxygen import api

YEARS = dict(start_year=2002, end_year=2023)
HEAVY = ('argo', 'meta', 'eke', 'surface_uv')


def step_argo():
    api.process_argo_txt_to_yearly_parquet_dask()


def step_meta():
    api.export_meta_centers()


def step_eke():
    api.export_glorys_eke_native_dask()


def step_meta_distance(force=False):
    api.build_argo_meta_radius_distance_table(**YEARS, search_max_radius_factor=2.0, num_workers=8, force=force)


def step_eligibility(force=False):
    api.build_argo_profile_eligibility_table(force=force)


def step_cohort():
    return api.build_scv_matched_control_cohort()


def step_identity():
    api.audit_scv_profile_identity()


def step_occurrence():
    api.build_argo_do_occurrence_table()
    api.summarize_argo_do_occurrence_by_eke()


def step_effects(cohort_path: Path, overwrite: bool):
    runner = Path(__file__).resolve().parent / 'run_scv_matched_effects.py'
    subprocess.run(
        [sys.executable, str(runner), '--cohort', str(cohort_path)]
        + (['--overwrite'] if overwrite else []), check=True,
    )


def step_scv_summaries():
    api.calculate_scv_core_oxygen_contrast()
    api.calculate_scv_matched_level_sensitivity()


def step_construction():
    api.describe_delta_do_construction(43111, 2012)  # Fig. 1a example profile


def step_surface_uv():
    api.build_glorys_surface_uv_cache()


def step_local_eke():
    api.build_argo_local_eke_table()
    api.summarize_argo_local_eke_association()


def step_polarity():
    api.calculate_argo_do_occurrence_by_polarity()


def step_watermass():
    api.calculate_scv_isopycnal_analog()
    api.calculate_scv_surface_matches()
    api.calculate_scv_core_oxygen_structure()


def step_peak_robustness():
    api.calculate_argo_peak_robustness()


STEPS = {
    'argo': step_argo, 'meta': step_meta, 'eke': step_eke,
    'eligibility': step_eligibility, 'meta_distance': step_meta_distance,
    'identity': step_identity, 'cohort': step_cohort,
    'occurrence': step_occurrence,
    'surface_uv': step_surface_uv, 'local_eke': step_local_eke, 'polarity': step_polarity,
    'effects': step_effects, 'scv_summaries': step_scv_summaries, 'watermass': step_watermass,
    'peak_robustness': step_peak_robustness,
    'construction': step_construction,
}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--steps', nargs='+', choices=list(STEPS), metavar='STEP',
                        help='run only these steps, in pipeline order: ' + ', '.join(STEPS))
    parser.add_argument('--from-raw', action='store_true', help='also run the heavy steps that read the raw archives')
    parser.add_argument('--cohort', type=Path,
                        help='existing matched-control parquet; skips matching')
    parser.add_argument('--overwrite', action='store_true', help='let run_scv_matched_effects.py replace its outputs')
    args = parser.parse_args(argv)
    if args.steps:
        selected = [name for name in STEPS if name in args.steps]
    elif args.from_raw:
        selected = list(STEPS)
    else:
        selected = [name for name in STEPS if name not in HEAVY]
    cohort_path = args.cohort.expanduser().resolve() if args.cohort is not None else None
    if cohort_path is not None:
        if not cohort_path.is_file():
            parser.error(f'cohort file not found: {cohort_path}')
        selected = [name for name in selected if name != 'cohort']
    elif 'effects' in selected and 'cohort' not in selected:
        parser.error('effects requires --cohort PATH or the cohort step')
    api.switch_region('global')
    for name in selected:
        print(f'[pipeline] {name}', flush=True)
        if name == 'effects':
            step_effects(cohort_path, args.overwrite)
        elif name == 'eligibility':
            step_eligibility(force='argo' in selected)
        elif name == 'meta_distance':
            step_meta_distance(force='meta' in selected or 'argo' in selected)
        elif name == 'cohort':
            cohort_path = STEPS[name]()
        else:
            STEPS[name]()


if __name__ == '__main__':
    main()
