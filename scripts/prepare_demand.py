"""Prepare 2050 hydrogen demand projections and national hydrogen-strategy classifications.

Inputs:  data/raw/Downscaled_REMIND-MAgPIE 3.3-4.8_data.xlsx (NGFS Phase V)
         data/raw/h2_export_summary.csv
Outputs: data/processed/h2_demand_2050.csv (Mt H2/yr; rows = ISO2, columns = scenario)
         data/processed/h2_export_focus.csv
"""

import pandas as pd

from scripts.common import (
    EXPORT_FOCUS, H2_DEMAND, PROCESSED_DIR, RAW_EXPORT_FOCUS, RAW_NGFS, STUDY_ISO2, iso3_to_iso2, name_to_iso2,
)

NGFS_MODEL = "Downscaling[REMIND-MAgPIE 3.3-4.8]"
NGFS_H2_VARIABLES = [
    "Final Energy|Hydrogen",
    "Final Energy|Industry|Hydrogen",
    "Final Energy|Other Sector|Hydrogen",
    "Final Energy|Residential and Commercial|Hydrogen",
    "Final Energy|Transportation|Hydrogen",
]
NGFS_SCENARIOS = {
    "Below 2°C": "Below 2°C",
    "Current Policies": "Current Policies",
    "Nationally Determined Contributions (NDCs)": "NDCs",
    "Net Zero 2050": "Net Zero 2050",
}
EJ_TO_MT_H2 = 8.33  # 1 EJ/yr of hydrogen at 120 MJ/kg (LHV)

EXPORT_FOCUS_MANUAL_ISO2 = {"Russia": "RU", "Turkey": "TR"}


def prepare_demand():
    """Sum the NGFS hydrogen final-energy variables for 2050 and convert EJ/yr to Mt H2/yr."""
    ngfs = pd.read_excel(RAW_NGFS)
    ngfs = ngfs[
        (ngfs["Model"] == NGFS_MODEL)
        & ngfs["Variable"].isin(NGFS_H2_VARIABLES)
        & ngfs["Scenario"].isin(list(NGFS_SCENARIOS))
    ].copy()

    ngfs["country_code"] = ngfs["Region"].apply(iso3_to_iso2).astype(str).str.strip().str.upper()
    ngfs = ngfs[ngfs["country_code"].isin(STUDY_ISO2)]
    ngfs["Scenario"] = ngfs["Scenario"].replace(NGFS_SCENARIOS)
    ngfs["demand_mt"] = ngfs["2050"] * EJ_TO_MT_H2

    return ngfs.groupby(["country_code", "Scenario"])["demand_mt"].sum().unstack("Scenario")


def prepare_export_focus():
    """Map each country's hydrogen-strategy orientation to its ISO2 code."""
    category = pd.read_csv(RAW_EXPORT_FOCUS)
    iso2 = category["Country"].apply(name_to_iso2).fillna(category["Country"].map(EXPORT_FOCUS_MANUAL_ISO2))
    return (
        category.assign(iso_a2=iso2)[["iso_a2", "Export_focus"]]
        .dropna(subset=["iso_a2"])
        .assign(iso_a2=lambda d: d["iso_a2"].astype(str).str.strip().str.upper())
        .drop_duplicates("iso_a2")
    )


if __name__ == "__main__":
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    demand = prepare_demand()
    demand.to_csv(H2_DEMAND, encoding="utf-8-sig")
    print(f"Saved {H2_DEMAND.name}: {demand.shape[0]} countries x {demand.shape[1]} scenarios")

    export_focus = prepare_export_focus()
    export_focus.to_csv(EXPORT_FOCUS, index=False)
    print(f"Saved {EXPORT_FOCUS.name}: {len(export_focus)} countries")
