"""Run all seven CMIP7 pathways with shared scenario-selection and CRN sampling."""

from pathlib import Path

import numpy as np
import pandas as pd

from sej2025_icesheets.config import YEARS
from sej2025_icesheets.historical import load_historical_constraints
from sej2025_icesheets.interpolation import interpolate_annual
from sej2025_icesheets.io import (
    write_annual_ice_sheet_projections,
    write_component_gmsl_projections,
)
from sej2025_icesheets.sampling import sample_coupled_rows
from sej2025_icesheets.scenario_selection import select_pathways

REPO = Path("/Users/ed881/Documents/GitHub/SEJ2025-icesheets")
FAIR_ROOT = Path(
    "/Users/ed881/Documents/GitHub/"
    "ice-sheet-sej-2025/data/CMIP7_FaIR_temp_trajectories"
)

COUPLED_FILE = (
    REPO / "data/input/monte_carlo_sej_samples/"
    "SEJ25_emulandice2050_recoupled_by_warming.csv"
)
HIST_FILE = (
    REPO / "data/input/historical_obs/"
    "imbie3_historical_constraints.npz"
)
OUTPUT_ROOT = REPO / "output/paper_validation/CMIP7"

# Preserve this ordering for reproducibility.
# Confirm against the original manuscript workflow before claiming exact matching.
PATHWAYS = ("H", "HL", "L", "LN", "M", "ML", "VL")


def main():
    # Assemble all seven pathways in one ordered collection.
    fair_paths = {
        f"ar7.{p}": FAIR_ROOT / f"ar7.{p}.temperature.fair.temperature_gsat.nc"
        for p in PATHWAYS
    }

    for path in [*fair_paths.values(), COUPLED_FILE, HIST_FILE]:
        if not path.is_file():
            raise FileNotFoundError(path)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    print("Selecting warming scenarios across all CMIP7 pathways...")

    # A shared RNG preserves sequential selection behavior across pathways.
    selection = select_pathways(fair_paths, family="CMIP7")

    print("Sampling coupled SEJ realizations with common random numbers...")

    coupled = pd.read_csv(COUPLED_FILE)
    sampled = sample_coupled_rows(
        selection,
        coupled,
        family="CMIP7",
    )

    # Historical constraints are shared across all pathways.
    historical, boundary, shifts = load_historical_constraints(HIST_FILE)

    summary = []

    for pathway in fair_paths:
        print(f"\nProcessing {pathway}...")

        # Preserve the within-pathway FaIR sample ordering.
        subset = sampled.loc[sampled["ssp"] == pathway].copy()
        subset = subset.reset_index(drop=True)

        if len(subset) != 2237:
            raise ValueError(
                f"{pathway}: expected 2237 realizations, found {len(subset)}"
            )

        sample_ids = subset["sample_id"].to_numpy()

        arrays, validation = interpolate_annual(
            subset,
            historical,
            boundary,
            shifts,
        )

        if not validation["allclose"].all():
            raise RuntimeError(f"Interpolation validation failed: {pathway}")

        out = OUTPUT_ROOT / pathway
        out.mkdir(parents=True, exist_ok=True)

        subset.to_csv(
            out / "sampled_sej2025_realizations.csv", index=False
        )
        validation.to_csv(
            out / "trajectory_validation.csv", index=False
        )

        write_annual_ice_sheet_projections(
            arrays=arrays,
            sample_ids=sample_ids,
            years=YEARS,
            output_file=out / "annual_ice_sheet_trajectories_2000_2300.nc",
        )

        write_component_gmsl_projections(
            arrays=arrays,
            years=YEARS,
            sample_ids=sample_ids,
            scenario=pathway,
            baseyear=2005,
            output_files={
                "EAIS": out / "eais_gslr.nc",
                "WAIS": out / "wais_gslr.nc",
                "GIS": out / "gris_gslr.nc",
                "AIS": out / "ais_gslr.nc",
            },
        )

        # Record the selected warming-class frequencies.
        counts = subset["selected_scenario"].value_counts()

        summary.append(
            {
                "pathway": pathway,
                "n_samples": len(subset),
                "LOW": int(counts.get("LOW", 0)),
                "INTERMEDIATE": int(counts.get("INTERMEDIATE", 0)),
                "HIGH": int(counts.get("HIGH", 0)),
            }
        )

        print(f"  Saved {len(subset)} realizations to {out}")

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(
        OUTPUT_ROOT / "cmip7_scenario_selection_summary.csv",
        index=False,
    )

    # Verify CRN assignments across pathways.
    # Same sample ID + same warming class must imply same coupled-row index.
    grouped = sampled.groupby(["sample_id", "selected_scenario"])
    unique_rows = grouped["sej2025_row_index"].nunique()

    if not (unique_rows == 1).all():
        raise RuntimeError("CMIP7 CRN consistency check failed")

    print("\n--- Scenario selection summary ---")
    print(summary_df.to_string(index=False))
    print("\nPASS: CMIP7 common-random-number assignments are consistent.")
    print("Completed all seven CMIP7 pathways.")


if __name__ == "__main__":
    main()
