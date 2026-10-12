"""Oxygen-peak occurrence by META polarity and SCV association."""

from pathlib import Path

import numpy as np
import pandas as pd

from oxygen.argo.local_eke import _cell_season_strata
from oxygen.argo.meta import build_argo_meta_radius_distance_table
from oxygen.core.config import _PROC_CFG
from oxygen.core.detection import _format_detection_value, DetectionConfig
from oxygen.core.region import _current_region_key
from oxygen.core.stats import _mantel_haenszel_from_strata, _stable_analysis_seed


_ARGO_DO_POLARITY_STRATA = ('cell_season', 'fine_cell_season', 'cell_season_year')


def _argo_do_polarity_config() -> dict:
    return _PROC_CFG['processing']['argo_do_polarity']


def calculate_argo_do_occurrence_by_polarity(
    thresholds: tuple[float, ...] = (20.0, 35.0, 50.0),
    output_dir: str | Path | None = None,
    save_data: bool = True,
) -> dict:
    """Estimate polarity contrasts and observed to expected counts by setting."""

    cfg = _argo_do_polarity_config()
    cfg_do = DetectionConfig()
    region_slug = _current_region_key()
    out_dir = (Path(output_dir) if output_dir is not None
               else cfg_do.output_dir('argo_do_occurrence_by_polarity', region_slug))
    occurrence = pd.read_parquet(cfg_do.output_dir('argo_do_occurrence', region_slug)
                                 / 'argo_do_occurrence_profiles.parquet')
    years = (int(occurrence['year'].min()), int(occurrence['year'].max()))
    meta = build_argo_meta_radius_distance_table(*years)
    frame = (occurrence[occurrence['meta_catalog_covered'].astype(bool)]
             .merge(meta[['Profile_number', 'nearest_meta_kind']], on='Profile_number', how='left',
                    validate='one_to_one')
             .sort_values('Profile_number').reset_index(drop=True))
    frame['lon_wrapped'] = ((frame['lon'].astype(np.float64) + 180.0) % 360.0) - 180.0
    ratio = frame['nearest_meta_radius_ratio'].to_numpy(np.float64)
    kind = frame['nearest_meta_kind'].str.lower()
    if not np.array_equal(kind.notna().to_numpy(), np.isfinite(ratio)):
        raise ValueError('The META distance cache and the occurrence table disagree on which profiles have a nearby eddy.')
    if frame['platform_number'].isna().any():
        raise ValueError('Every profile needs a platform number for the float bootstrap.')
    anticyclonic = kind.isin(['acs', 'acl']).to_numpy()
    cyclonic = kind.isin(['cs', 'cl']).to_numpy()
    associated = frame['meta_associated'].astype(bool).to_numpy()
    scv = frame['scv_associated'].astype(bool).to_numpy()
    # A catalog match with an unsupported core is neither an SCV case nor a background profile.
    reference = (~frame['scv_catalog_linked'].to_numpy(bool)).astype(np.float64)
    is_ke = frame['is_ke'].astype(bool).to_numpy()
    scopes = {'Global': np.ones(len(frame), bool), 'KE': is_ke, 'Outside KE': ~is_ke}
    positive = {float(t): frame[f'has_delta_do_{_format_detection_value(float(t))}'].astype(bool).to_numpy()
                for t in thresholds}
    platform = pd.factorize(frame['platform_number'])[0]
    n_platforms = int(platform.max()) + 1
    draws, base_seed = int(cfg['bootstrap_iterations']), int(cfg['random_seed'])
    unit = np.ones(len(frame))

    def float_weights(rng: np.random.Generator) -> np.ndarray:
        return np.bincount(rng.integers(0, n_platforms, n_platforms), minlength=n_platforms)[platform].astype(np.float64)

    radii = np.asarray([float(value) for value in cfg['radial_radii']])
    if radii.max() > float(meta['search_max_radius_factor'].iloc[0]):
        raise ValueError('radial_radii exceed the radius factor covered by the META distance cache.')
    n_radii = len(radii)

    level = np.full(len(frame), n_radii)
    level[np.isfinite(ratio)] = np.searchsorted(radii, ratio[np.isfinite(ratio)], side='left')
    cell_deg = float(cfg['stratum_cell_deg'])
    strata = pd.factorize(_cell_season_strata(frame, cell_deg))[0]
    n_strata = int(strata.max()) + 1
    groups = [(scope, group, np.flatnonzero(scope_mask & group_mask))
              for scope, scope_mask in scopes.items()
              for group, group_mask in (('anticyclonic', anticyclonic), ('cyclonic', cyclonic),
                                        ('all', anticyclonic | cyclonic), ('scv', scv))]
    keys = [(scope, group, radius) for scope, group, _ in groups for radius in ((np.nan,) if group == 'scv' else radii)]

    def tally(values: np.ndarray) -> np.ndarray:
        return np.concatenate([[values[index].sum()] if group == 'scv'
                               else np.cumsum(np.bincount(level[index], values[index], n_radii + 1)[:n_radii])
                               for _, group, index in groups])

    def observed_expected(weight: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        total = np.bincount(strata, weight * reference, n_strata)
        rate = np.divide(np.bincount(strata, weight * reference * y, n_strata), total, out=np.full(n_strata, np.nan),
                         where=total > 0)[strata]

        referenced = np.isfinite(rate)
        return tally(weight * y * referenced), tally(np.where(referenced, weight * rate, 0.0))

    profiles = tally(unit)
    profiles_with_reference = tally((np.bincount(strata, reference, n_strata) > 0)[strata].astype(np.float64))
    outcome = {t: y.astype(np.float64) for t, y in positive.items()}
    rng = np.random.default_rng(_stable_analysis_seed(base_seed, 'argo_do_occurrence_by_polarity',
                                                      'relative_occurrence'))
    boot = {t: np.empty((draws, len(keys))) for t in outcome}
    for draw in range(draws):
        weight = float_weights(rng)
        for t, y in outcome.items():
            observed, expected = observed_expected(weight, y)
            with np.errstate(invalid='ignore', divide='ignore'):
                boot[t][draw] = observed / expected
    rows = []
    for t, y in outcome.items():
        low = np.nanquantile(boot[t], 0.025, axis=0, method='lower')
        high = np.nanquantile(boot[t], 0.975, axis=0, method='higher')
        observed, expected = observed_expected(unit, y)
        for k, (scope, group, radius) in enumerate(keys):
            rows.append({
                'threshold_umol_kg': t, 'scope': scope, 'group': group, 'radius': radius,
                'profiles': int(profiles[k]), 'profiles_with_reference': int(profiles_with_reference[k]),
                'anomaly_profiles': int(round(observed[k])), 'expected_anomaly_profiles': expected[k],
                'observed_over_expected': observed[k] / expected[k] if expected[k] > 0 else np.nan,
                'ci_low': low[k], 'ci_high': high[k], 'bootstrap_draws': draws,
            })
    relative = pd.DataFrame(rows)

    strata_codes = {
        'cell_season': _cell_season_strata(frame, cell_deg),
        'fine_cell_season': _cell_season_strata(frame, float(cfg['fine_cell_deg'])),
        'cell_season_year': (_cell_season_strata(frame, cell_deg).astype(np.int64) * (years[1] - years[0] + 1)
                             + frame['year'].to_numpy() - years[0]),
    }
    cases = []
    for variant in _ARGO_DO_POLARITY_STRATA:
        for scope, scope_mask in scopes.items():
            index = np.flatnonzero(associated & scope_mask)
            local = pd.factorize(strata_codes[variant][index])[0]
            n_local = int(local.max()) + 1
            exposed = anticyclonic[index]
            mixed = (np.bincount(local, exposed, n_local) > 0) & (np.bincount(local, ~exposed, n_local) > 0)
            for t, y in positive.items():
                cases.append({'strata': variant, 'scope': scope, 'threshold': t, 'index': index, 'n_local': n_local,
                              'cell': local * 4 + 2 * (~exposed) + (~y[index]), 'exposed': exposed, 'y': y[index],
                              'mixed_share': float(mixed[local].mean())})

    def case_odds_ratio(case: dict, weight: np.ndarray) -> float:
        counts = np.bincount(case['cell'], weight[case['index']], 4 * case['n_local']).reshape(-1, 4)
        return _mantel_haenszel_from_strata(counts[:, 0], counts[:, 1], counts[:, 2], counts[:, 3])

    rng = np.random.default_rng(_stable_analysis_seed(base_seed, 'argo_do_occurrence_by_polarity', 'odds_ratio'))
    or_boot = np.empty((draws, len(cases)))
    for draw in range(draws):
        weight = float_weights(rng)
        or_boot[draw] = [case_odds_ratio(case, weight) for case in cases]
    odds_ratios = pd.DataFrame([{
        'strata': case['strata'], 'scope': case['scope'], 'threshold_umol_kg': case['threshold'],
        'anticyclonic_profiles': int(case['exposed'].sum()),
        'anticyclonic_positives': int((case['exposed'] & case['y']).sum()),
        'cyclonic_profiles': int((~case['exposed']).sum()),
        'cyclonic_positives': int((~case['exposed'] & case['y']).sum()),
        'floats': int(np.unique(platform[case['index']]).size), 'share_in_mixed_strata': case['mixed_share'],
        'mh_or': case_odds_ratio(case, unit),
        'or_ci_low': np.nanpercentile(or_boot[:, k], 2.5), 'or_ci_high': np.nanpercentile(or_boot[:, k], 97.5),
        'bootstrap_draws': draws,
    } for k, case in enumerate(cases)])

    if save_data:
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, table in (('argo_do_polarity_relative_occurrence', relative),
                            ('argo_do_polarity_odds_ratios', odds_ratios)):
            table.to_parquet(out_dir / f'{name}.parquet', index=False)
            table.to_csv(out_dir / f'{name}.csv', index=False)
        print(f'[*] Argo ΔDO polarity tables saved to {out_dir}')
    main = odds_ratios[odds_ratios['strata'].eq('cell_season') & odds_ratios['threshold_umol_kg'].eq(35.0)]
    print('[polarity] ΔDO35 MH OR: ' + '; '.join(
        f'{r.scope} {r.mh_or:.2f} ({r.or_ci_low:.2f}–{r.or_ci_high:.2f})' for r in main.itertuples()), flush=True)
    return {'relative_occurrence': relative, 'odds_ratios': odds_ratios, 'output_dir': str(out_dir)}
