"""Resolve input paths relative to the repository root."""

from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_repo_path(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def _load_region_config(config_path: str | Path = 'config/regions.yml', region: str | None = None):
    cfg = _load_yaml(config_path)
    key = region or cfg['default_region']
    return dict(cfg['regions'][key], _region_key=key)


def _load_yaml(path: str | Path) -> dict:
    """Read a required YAML file relative to the repository."""
    p = _resolve_repo_path(path)
    if not p.exists():
        raise FileNotFoundError(f'Config file not found: {p}')
    with open(p, 'r') as f:
        return yaml.safe_load(f) or {}


def _resolve_repo_paths(cfg: dict) -> dict:
    cfg = dict(cfg)
    cfg['paths'] = {key: str(_resolve_repo_path(value)) for key, value in (cfg.get('paths') or {}).items()}
    return cfg


_PATHS_CFG = _resolve_repo_paths(_load_yaml('config/paths.yml'))

_PROC_CFG = _load_yaml('config/processing.yml')
_SCV_CORE_GAP_PROFILES = frozenset(_PROC_CFG['processing']['scv_core_gap_profiles'])

tmp_parquet_path = Path(_PATHS_CFG.get('paths', {}).get('argo_intermediate', './Argo_data_tmp'))

argo_path = Path(_PATHS_CFG.get('paths', {}).get('argo_parquet', './Argo_data'))

Glorys_path = _PATHS_CFG.get('paths', {}).get('glorys_root', '../copernicus/GLORYS')

glorys_processed_root = Path(_PATHS_CFG.get('paths', {}).get('glorys_processed', './GLORYS_processed'))

META_root_path = Path(_PATHS_CFG.get('paths', {}).get('meta_root', '../META3.2_DT_allsat'))

plots_output_root = Path(_PATHS_CFG.get('paths', {}).get('plots_output', './plot_outputs'))

_mccoy_scv_csv = Path(
    _PATHS_CFG.get('paths', {}).get('mccoy_scv_csv', './data/mccoy2020_scv/SCVs.csv')
)


circle_enlargement_factor = float(
    _PROC_CFG.get('processing', {}).get('circle_enlargement_factor', 1.2)
)

def _scv_matched_control_config() -> dict:
    return _PROC_CFG['processing']['scv_matched_control']


_woa23_root = Path(_PATHS_CFG['paths']['woa23_root'])

_glorys_surface_uv_cache_root = Path(_PATHS_CFG['paths']['glorys_surface_uv_cache'])
