"""Focused checks for standalone producers and cohort hand-off, without raw archives."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from oxygen import api
from oxygen.argo import euler
from oxygen.core.stats import _mantel_haenszel_from_strata
from oxygen.argo.scv import effects, identity, matched_control, oxygen_structure
from papers.argo_meta_scv import run_pipeline as pipeline
from oxygen.argo.scv.robustness import _density_delta


class PipelineInputTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def test_identity_uses_position_and_calendar_day_even_at_identical_pressure(self):
        path = self.root / 'SCVs.csv'
        pd.DataFrame({
            'ID': [2, 3, 4], 'Platform': [9, 9, 10], 'Cycle': [1, 2, 3],
            'Longitude': [-179.0, -179.0, 0.0], 'Latitude': 27.0, 'Core_Pressure': 500,
            'Shallow_Pressure': 450, 'Deep_Pressure': 580, 'SCV_Type': ['S', 'M', 'M'],
            'Cycle_ISO_DateTime_UTC': ['2010-01-01', '2010-01-04', '2010-01-05']
        }).to_csv(path, index=False)
        casts = pd.DataFrame({
            'Profile_number': [11, 12, 13], 'Platform_number': 9, 'Year': 2010, 'Month': 1,
            'Day': [1, 4, 3], 'Longitude': [181.01, -178.7, -179.0], 'Latitude': 27.
        })
        casts.to_parquet(self.root / 'Argo2010.parquet')
        audit = identity.audit_scv_profile_identity(mccoy_csv=path, argo_data_dir=self.root,
                                                    start_year=2010, end_year=2010, save_data=False)
        self.assertEqual(audit['anchors'].profile_number.tolist(), [11])
        self.assertEqual(audit['adjudication'].current_date_position_status.tolist(),
                         ['metadata-supported', 'position-mismatch', 'no-window-candidate'])

    def test_missing_annual_input_cannot_create_a_partial_catalog(self):
        with self.assertRaises(FileNotFoundError):
            api.build_argo_profile_eligibility_table(argo_data_dir=self.root, workers=1,
                                                      output_dir=self.root, force=True)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_clean_depth_before_matching_and_no_float_duplication(self):
        a = dict(Profile_number=9, year=2012, month=12, lon=146., lat=31., basin='Pacific',
                 is_ke=True, eke_quantile_bin=1, clean_min_depth_m=100., clean_max_depth_m=800.,
                 mean_eke=0.02, platform_number=9, core_depth_m=500., core_pressure_db=502.,
                 catalog_row_id=5, scv_type='M')
        pool = pd.DataFrame([dict(a, Profile_number=i, platform_number=platform,
                                  clean_max_depth_m=limit, lon=lon, month=1)
                             for i, platform, limit, lon in [(1, 10, 549., 146.), (2, 11, 800., 147.),
                                                            (3, 11, 800., 148.), (4, 12, 800., 149.)]])
        q, flow = matched_control._allocate(pd.DataFrame([a]), pool,
                                            matched_control._scv_matched_control_config())
        self.assertEqual(flow.eligible_candidates.item(), 2)
        self.assertEqual(q.Profile_number.tolist(), [9, 2, 4])

    def test_core_gap_uses_measured_bracket_and_target_pressure(self):
        col = {'measured_ts_pressure_db': np.array([960., 1040.])}
        self.assertFalse(effects._scv_core_ts_support(col, 1000.)['core_ts_supported'])
        self.assertTrue(effects._scv_core_ts_support(col, 1001.)['core_ts_supported'])
        self.assertFalse(effects._scv_core_ts_support(col, 1050.)['core_ts_supported'])

    def test_density_reference_requires_bracketing(self):
        cast = pd.DataFrame(dict(Depth=[300., 350., 400.], DO=[150., 190., 150.],
                                 Temperature=[15., 13., 11.], Salinity=35., Latitude=25., Longitude=160.))
        self.assertAlmostEqual(_density_delta(cast, 300., 350., 400.), 40.)
        cast.loc[1, 'Temperature'] = 18.
        self.assertTrue(np.isnan(_density_delta(cast, 300., 350., 400.)))

    def test_text_snapshot_numbers_pairs_across_years(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            rows = pd.DataFrame({'WMO': [22, 11], 'Cycle': 9, 'Lon': 151., 'Lat': 25.,
                                 'Year': [2002, 2003], 'Month': 4, 'Day': 12, 'Depth': 440.,
                                 'Temp_Adjusted': 14., 'DOXY_Adjusted': [165., -999.],
                                 'PSAL_Adjusted': 34., 'Temp_Adjusted_Flag': 1,
                                 'DOXY_Adjusted_Flag': 1, 'PSAL_Adjusted_Flag': 1})
            rows.to_csv(root / 'sample.txt', sep='\t', index=False)
            api.process_argo_txt_to_yearly_parquet_dask(root, root / 'work', root)
            self.assertEqual(api.load_argo_data(2002, root).Profile_number.item(), 2)
            self.assertTrue(api.load_argo_data(2003, root).DO.isna().item())

    def test_missing_land_geometry_stops_eke_binning(self):
        grid = {'lon_edges': np.array([0., 1.]), 'lat_edges': np.array([0., 1.])}
        with patch.object(euler, '_load_world_geodataframe', side_effect=FileNotFoundError):
            with self.assertRaises(FileNotFoundError):
                euler._build_ocean_mask_for_grid(grid)

    def test_duplicate_depth_prefers_oxygen_qc_then_input_order(self):
        cast = pd.DataFrame({
            'Profile_number': 11, 'Platform_number': 100,
            'Depth': [300., 350., 400., 400., 400., 450., 500.],
            'DO': [120., 130., 150., 160., 170., 130., 110.],
            'DO_Flag': ['1', '1', '8', '2', '2', '1', '1'],
            'Temperature': 12., 'Salinity': 35.,
        })
        clean, qc = api._prepare_do_profile_for_detection(cast, api.DetectionConfig())
        self.assertEqual(clean.loc[clean.Depth == 400, 'DO'].item(), 160.)
        self.assertEqual(qc['duplicate_depth_rows_removed'], 2)

    def test_weighted_odds_preserve_empty_and_one_sided_strata(self):
        counts = np.array([[1, 0, 0, 2], [0, 1, 1, 0], [0, 0, 0, 0]]).T
        odds = _mantel_haenszel_from_strata
        self.assertAlmostEqual(odds(*counts, weights=np.array([3, 1, 1])), 4.)
        self.assertTrue(np.isinf(odds(*counts, weights=np.array([1, 0, 1]))))
        self.assertEqual(odds(*counts, weights=np.array([0, 1, 1])), 0.)
        self.assertTrue(np.isnan(odds(*counts, weights=np.array([0, 0, 1]))))

    def test_core_properties_use_their_own_observations(self):
        raw = pd.DataFrame({
            'Profile_number': 11, 'Platform_number': 100, 'Latitude': 20., 'Longitude': -65.,
            'Depth': [300., 350., 400., 500., 550., 700., 750., 800.],
            'DO': [120., 130., 140., 200., 150., 135., 125., 100.],
            'Temperature': np.linspace(16., 10., 8), 'Salinity': 35.,
            'Temperature_Flag': 1, 'DO_Flag': [1, 1, 1, 1, 1, 1, 1, 4], 'Salinity_Flag': [1, 1, 1, 4, 1, 1, 1, 1],
        })
        queue = pd.DataFrame({'profile_number': [11], 'year': [2012]})
        with patch.object(effects, 'load_argo_data', return_value=raw):
            joint = effects._scv_queue_profile_columns(queue)[11]
            oxy = effects._scv_queue_profile_columns(queue, support='oxygen')[11]
            hydro = effects._scv_queue_profile_columns(queue, support='hydrography')[11]
        self.assertNotIn(500., joint['depth'])
        self.assertNotIn(800., joint['depth'])
        self.assertIn(500., oxy['depth'])
        self.assertNotIn(800., oxy['depth'])
        self.assertNotIn(500., hydro['depth'])
        self.assertIn(800., hydro['depth'])

    def test_core_observation_does_not_require_a_local_reference(self):
        profiles = pd.DataFrame({'Profile_number': [11, 12, 13], 'scv_associated': True, 'year': 2012,
                                 'platform_number': 100, 'lat': 20., 'lon': -65.})
        lens = pd.DataFrame({'anchor_profile_number': [11, 12, 13], 'core_depth_m': [500., 590., 850.],
                             'mccoy_scv_type': 'S'})
        col = {'depth': np.array([400., 500., 550., 700., 710., 720.]),
               'do': np.array([140., 180., 150., 135., 125., 100.])}
        with patch.object(pd, 'read_parquet', return_value=profiles), \
                patch.object(oxygen_structure, '_scv_anchor_lens_records', return_value=lens), \
                patch.object(oxygen_structure, '_scv_queue_profile_columns', return_value=dict.fromkeys([11, 12, 13], col)):
            s = api.calculate_scv_core_oxygen_structure(save_data=False)['structure'].set_index('profile_number')
        self.assertEqual(s.loc[11, 'core_reference_status'], 'bracketed')
        self.assertEqual(s.loc[12, 'core_oxygen'], 146.)
        self.assertTrue(pd.isna(s.loc[12, 'core_reference_oxygen']))
        self.assertTrue(pd.isna(s.loc[12, 'core_reference_lower_depth_m']))
        self.assertEqual(s.loc[12, 'oxygen_structure'], 'unassessable')
        self.assertTrue(pd.isna(s.loc[13, 'core_oxygen']))

    def test_pipeline_passes_newly_produced_cohort_path(self):
        path = self.root / 'new_location_specific_name.parquet'
        build = Mock(return_value=path)
        with patch.dict(pipeline.STEPS, {'cohort': build}), \
                patch.object(pipeline, 'step_effects') as estimate, \
                patch.object(pipeline.api, 'switch_region'):
            pipeline.main(['--steps', 'cohort', 'effects'])
        build.assert_called_once_with()
        estimate.assert_called_once_with(path, False)

    def test_archived_cohort_skips_new_matching(self):
        path = self.root / 'paper_cohort.parquet'
        path.touch()
        build = Mock()
        with patch.dict(pipeline.STEPS, {'cohort': build}), \
                patch.object(pipeline, 'step_effects') as estimate, \
                patch.object(pipeline.api, 'switch_region'):
            pipeline.main(['--steps', 'cohort', 'effects', '--cohort', str(path)])
        build.assert_not_called()
        estimate.assert_called_once_with(path, False)

    def test_effects_only_requires_explicit_input(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            pipeline.main(['--steps', 'effects'])
        self.assertEqual(raised.exception.code, 2)

    def test_runner_receives_selected_cohort_argument(self):
        path = self.root / 'selected.parquet'
        with patch.object(pipeline.subprocess, 'run') as execute:
            pipeline.step_effects(path, True)
        arguments = execute.call_args.args[0]
        self.assertEqual(arguments[arguments.index('--cohort') + 1], str(path))
        self.assertIn('--overwrite', arguments)

    def test_common_grid_is_available_without_model_files(self):
        levels, top, bottom = effects._common_vertical_grid_cells()
        self.assertEqual(len(levels), 75)
        self.assertTrue(np.all(np.diff(levels) > 0))
        self.assertTrue(np.all(top <= levels))
        self.assertTrue(np.all(levels <= bottom))
        np.testing.assert_array_equal(top[1:], bottom[:-1])


if __name__ == '__main__':
    unittest.main()
