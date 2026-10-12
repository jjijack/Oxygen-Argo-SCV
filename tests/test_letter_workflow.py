"""Test the inputs and entry points for the Argo analysis."""
import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

from oxygen import api

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'papers/argo_meta_scv' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class LetterWorkflowTests(unittest.TestCase):
    def test_producers_precede_their_consumers(self):
        pipeline = load_script('run_pipeline')
        order = list(pipeline.STEPS)
        for before, after in [('identity', 'occurrence'), ('occurrence', 'local_eke'),
                              ('surface_uv', 'local_eke'), ('occurrence', 'polarity'),
                              ('effects', 'scv_summaries'), ('scv_summaries', 'watermass'),
                              ('eligibility', 'meta_distance'), ('meta_distance', 'cohort'),
                              ('identity', 'cohort'), ('effects', 'peak_robustness')]:
            self.assertLess(order.index(before), order.index(after))
        self.assertIn('surface_uv', pipeline.HEAVY)

    def test_watermass_uses_existing_core_comparison(self):
        pipeline = load_script('run_pipeline')
        with patch.object(api, 'calculate_scv_isopycnal_analog') as analog, \
             patch.object(api, 'calculate_scv_surface_matches') as surface, \
             patch.object(api, 'calculate_scv_core_oxygen_structure') as structure, \
             patch.object(api, 'calculate_scv_core_oxygen_contrast') as contrast:
            pipeline.step_watermass()
        analog.assert_called_once_with()
        surface.assert_called_once_with()
        structure.assert_called_once_with()
        contrast.assert_not_called()

    def test_package_maps_current_figures_and_data_s1(self):
        assemble = load_script('assemble_argo_paper_package')
        self.assertEqual(assemble.REVIEWED_FIGURES, ('Fig1', 'Fig2', 'Fig3',
                                                     'FigS1', 'FigS2', 'FigS3', 'FigS4', 'FigS5'))
        self.assertTrue(callable(api.plot_argo_letter_figures))
        self.assertEqual(assemble.FIGURE_SOURCES['fig1c_relative_occurrence.csv'],
                         'plot_argo_do_occurrence_by_eddy_setting/relative_occurrence.csv')
        self.assertEqual(assemble.FIGURE_SOURCES['figS2a_eke_bins.csv'],
                         'plot_argo_do_occurrence_overview/eke_bins.csv')
        self.assertEqual(assemble.FIGURE_SOURCES['figS5b_analog_variants.csv'],
                         'plot_scv_watermass_details/analog_variants.csv')
        self.assertNotIn('tableS5_positive_anchors.csv', assemble.TABLES)
        self.assertIn('Data S1', assemble.DATA_S1_README)



if __name__ == '__main__':
    unittest.main()
