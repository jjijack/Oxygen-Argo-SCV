#!/usr/bin/env python
"""Render the three main figures, five SI figures, six SI tables and Data S1."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from oxygen import api
from oxygen.argo.figures.scv_cases import _LETTER_CASE_TITLES


def main() -> None:
    api.switch_region('global')
    api.export_argo_occurrence_sources(43111)
    api.export_argo_eddy_setting_sources()
    api.export_scv_case_sources('ke_atlantic_peru_chile', list(_LETTER_CASE_TITLES))
    api.export_scv_core_sources()
    api.export_argo_local_eke_sources()
    api.export_scv_watermass_sources()
    api.export_argo_sampling_sources()
    api.export_scv_matched_effect_tables()
    api.plot_argo_letter_figures(save_sources=True)
    assemble = Path(__file__).resolve().parent / 'assemble_argo_paper_package.py'
    subprocess.run([sys.executable, str(assemble)], check=True)


if __name__ == '__main__':
    main()
