"""Sample coupled SEJ2025 ice-sheet projection realizations.

This module selects Monte Carlo realizations from a precomputed CSV
containing coupled ice-sheet projections for EAIS, WAIS, and Greenland.

Each row represents a jointly sampled realization containing 2050
emulandice-derived constraints and SEJ projections for 2100, 2200,
and 2300 under the LOW, INTERMEDIATE, and HIGH warming scenarios.

The dependence structure among ice-sheet components and projection
years was established during offline preprocessing. This module
preserves that dependence by sampling complete rows rather than
independently sampling individual components or projection years.

The selected warming scenario determines which projection columns
are extracted from the sampled coupled realization.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CMIP6_SAMPLE_SEED, CMIP7_CRN_SEED, SCENARIO_CODES, SCENARIOS


def crn_indices_by_sample_id(selection, n_rows, seed=CMIP7_CRN_SEED):
    """Shared FaIR IDs use the same row in a given scenario across pathways."""
    ids = pd.to_numeric(selection["sample_id"], errors="raise").to_numpy()
    if not np.isfinite(ids).all() or not np.array_equal(ids, np.floor(ids)):
        raise ValueError("CMIP7 CRN requires integer FaIR IDs")
    ids = ids.astype(np.int64)
    pathways = selection["ssp"].astype(str).to_numpy()
    sets = []
    for p in pd.unique(pathways):
        group = ids[pathways == p]
        if len(np.unique(group)) != len(group):
            raise ValueError(f"Duplicate ID in {p}")
        sets.append(set(group.tolist()))
    if any(x != sets[0] for x in sets[1:]):
        raise ValueError("All CMIP7 pathways must use identical FaIR sample-ID sets")
    ordered = np.array(sorted(sets[0]), dtype=np.int64)
    positions = np.searchsorted(ordered, ids)
    rng = np.random.default_rng(seed)
    streams = {s: rng.integers(0, n_rows, size=len(ordered)) for s in SCENARIOS}
    selection_s = selection["selected_scenario"].to_numpy()
    result = np.full(len(selection), -1, dtype=np.int64)
    for s in SCENARIOS:
        mask = selection_s == s
        result[mask] = streams[s][positions[mask]]
    if (result < 0).any():
        raise ValueError("Invalid selected warming scenario")
    return result


def sample_coupled_rows(selection, coupled, family="CMIP6", seed=None):
    """Sample complete coupled SEJ2025 trajectories for selected warming scenarios.

    Each Monte Carlo realization selects one entire row from the
    precomputed coupled SEJ dataset. The selected warming scenario
    then determines which 2050, 2100, 2200, and 2300 endpoint values
    are extracted for EAIS, WAIS, and Greenland.

    Sampling complete rows preserves the offline dependence structure
    among ice-sheet components and projection years. No additional
    correlation or rank-matching procedure is performed here.

    Parameters
    ----------
    selection : pandas.DataFrame
        FaIR scenario-selection results, including selected_scenario.
        CMIP7 additionally requires sample_id and ssp columns.

    coupled : pandas.DataFrame
        Precomputed coupled SEJ Monte Carlo realizations. Rows contain
        projected contributions for all ice-sheet components,
        warming scenarios, and endpoint years.

    family : {"CMIP6", "CMIP7"}

    seed : int, optional
        Override the default sampling seed for reproducibility.

    Returns
    -------
    pandas.DataFrame
        Original scenario-selection information augmented with:
            - Selected coupled trajectory row indices and identifiers
            - Sampling-method metadata
            - 2050 projection knots (cm)
            - 2100, 2200, and 2300 SEJ endpoint values (mm)

        The resulting DataFrame is passed to interpolate_annual().
    """
    family = family.upper()
    if family == "CMIP6":
        rng = np.random.default_rng(CMIP6_SAMPLE_SEED if seed is None else seed)
        row_idx = rng.choice(len(coupled), size=len(selection), replace=True)
    elif family == "CMIP7":
        row_idx = crn_indices_by_sample_id(
            selection, len(coupled), CMIP7_CRN_SEED if seed is None else seed
        )
    else:
        raise ValueError("family must be CMIP6 or CMIP7")
    result = selection.reset_index(drop=True).copy()
    result["sej2025_row_index"] = row_idx
    result["sej_sampling_rule"] = (
        "CMIP6_independent_rng_with_replacement"
        if family == "CMIP6"
        else "CMIP7_CRN_shared_FaIR_sample_id_separate_warming_streams"
    )
    result["coupled_trajectory_id"] = (
        coupled.iloc[row_idx]["coupled_trajectory_id"].to_numpy()
        if "coupled_trajectory_id" in coupled
        else row_idx
    )
    selected = result["selected_scenario"].to_numpy()
    for component in ("E", "W", "G"):
        result[f"KNOT_{component}_2050_cm"] = np.nan
        for yr in ("21", "22", "23"):
            result[f"{component}_{yr}"] = np.nan
    for scenario, code in SCENARIO_CODES.items():
        mask = selected == scenario
        if not mask.any():
            continue
        rows = coupled.iloc[row_idx[mask]]
        for component in ("E", "W", "G"):
            source = f"EMU2050_{component}{code}_cm"
            if source not in coupled:
                raise KeyError(source)
            result.loc[mask, f"KNOT_{component}_2050_cm"] = rows[source].to_numpy(float)
            for year in ("21", "22", "23"):
                source = f"{component}{code}_{year}"
                if source not in coupled:
                    raise KeyError(source)
                result.loc[mask, f"{component}_{year}"] = rows[source].to_numpy(float)
    endpoints = [f"KNOT_{v}_2050_cm" for v in ("E", "W", "G")] + [
        f"{v}_{y}" for v in ("E", "W", "G") for y in ("21", "22", "23")
    ]
    if result[endpoints].isna().any().any():
        raise ValueError("Missing sampled endpoint")
    return result
