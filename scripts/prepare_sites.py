"""Prepare site-level hydrogen results and country boundaries for the study area.

Inputs:  data/raw/asean_data.parquet, data/raw/country_shapes.parquet
Outputs: data/processed/sites_study_area.parquet,
         data/processed/country_boundaries_study_area.parquet
"""

import geopandas as gpd
import numpy as np
import pandas as pd

from scripts.common import (
    BOUNDARIES, LCOH_BINS, LCOH_LABELS, PROCESSED_DIR, RAW_COUNTRY_SHAPES, RAW_SITES, SITES, STUDY_ISO2,
)

LCOH_UPPER_QUANTILE = 0.9999

RISK_COLUMNS = ["bws_label", "drr_label", "rfr_label", "cfr_label", "CON_label", "pga_label"]
SOURCE_COLUMNS = [
    "country_code", "geometry",
    "solar_lcoh", "wind_lcoh", "solar_lcoh_crp", "wind_lcoh_crp",
    "solar_annual_h2_kg", "wind_annual_h2_kg",
    "s2_rank", *RISK_COLUMNS,
]


def prepare_sites():
    """Select the lower-cost resource per site, derive LCOH classes and annual output (Mt/yr)."""
    sites = gpd.read_parquet(RAW_SITES, columns=SOURCE_COLUMNS)
    sites = sites[sites["country_code"].isin(STUDY_ISO2)]

    sites["resource_type"] = np.where(sites["solar_lcoh"] <= sites["wind_lcoh"], "solar", "wind")
    sites["lcoh"] = sites[["solar_lcoh", "wind_lcoh"]].min(axis=1)
    sites = sites[sites["lcoh"].le(sites["lcoh"].quantile(LCOH_UPPER_QUANTILE))].copy()

    sites["lcoh_crp"] = sites[["solar_lcoh_crp", "wind_lcoh_crp"]].min(axis=1)
    sites["lcoh_bin"] = pd.cut(sites["lcoh"], bins=LCOH_BINS, labels=LCOH_LABELS, right=False)
    sites["lcoh_bin_crp"] = pd.cut(sites["lcoh_crp"], bins=LCOH_BINS, labels=LCOH_LABELS, right=False)
    sites["annual_h2_Mt"] = np.where(
        sites["resource_type"] == "solar", sites["solar_annual_h2_kg"], sites["wind_annual_h2_kg"]
    ) / 1e9
    return sites


def prepare_boundaries():
    shapes = gpd.read_parquet(RAW_COUNTRY_SHAPES).to_crs("EPSG:4326")
    return shapes[shapes["iso_a2"].isin(STUDY_ISO2)][["iso_a2", "geometry"]]


if __name__ == "__main__":
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    sites = prepare_sites()
    sites.to_parquet(SITES, index=False)
    print(f"Saved {SITES.name}: {len(sites):,} sites")

    boundaries = prepare_boundaries()
    boundaries.to_parquet(BOUNDARIES, index=False)
    print(f"Saved {BOUNDARIES.name}: {len(boundaries):,} polygons")
