"""Extract ASEAN steel, chemical and cement plants and ports.

Inputs:  Global Energy Monitor plant trackers and the World Bank ports dataset (data/raw/)
Output:  data/processed/industry_asean.xlsx (one sheet per layer; geometry stored as full-precision WKT)
"""

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

from scripts.common import (
    ASEAN_NAMES, INDUSTRY, PROCESSED_DIR, RAW_CEMENT, RAW_CHEMICAL, RAW_PORTS, RAW_STEEL,
)

STEEL_PLANT_COLUMNS = ["GEM plant ID", "Plant name (English)", "Country/area", "Coordinates", "Municipality"]
STEEL_CAPACITY_COLUMNS = [
    "GEM plant ID", "Status", "Main production equipment",
    "Nominal crude steel capacity (ttpa)", "Nominal BOF steel capacity (ttpa)",
    "Nominal EAF steel capacity (ttpa)", "Nominal IF steel capacity (ttpa)",
    "Other/unspecified steel capacity (ttpa)", "Nominal iron capacity (ttpa)",
    "Nominal BF capacity (ttpa)", "Nominal DRI capacity (ttpa)",
    "Other/unspecified iron capacity (ttpa)",
]
CHEMICAL_COLUMNS = [
    "GEM plant ID", "Plant name (English)", "Coordinates", "Country/area",
    "GEM wiki page", "Primary products", "Secondary products", "Feedstock",
]
CEMENT_COLUMNS = [
    "GEM Plant ID", "GEM Asset name (English)", "Country/Area", "Coordinates",
    "Municipality", "Subnational unit",
    "Cement Capacity (millions metric tonnes per annum)",
    "Clinker Capacity (millions metric tonnes per annum)",
    "Majority Cement Type", "Cement Color", "Operating status", "Plant type",
    "Production type", "CCS/CCUS", "Alternative Fuel", "Clay Calcination",
]


def to_point_gdf(df, coord_col="Coordinates", crs="EPSG:4326"):
    """Convert a 'latitude, longitude' text column into point geometries."""
    latlon = df[coord_col].astype(str).str.strip().str.split(",", expand=True).astype(float)
    geometry = [Point(lon, lat) for lat, lon in zip(latlon[0], latlon[1])]
    return gpd.GeoDataFrame(df.drop(columns=[coord_col]), geometry=geometry, crs=crs)


def load_steel():
    plants = pd.read_excel(RAW_STEEL, sheet_name="Plant data", usecols=STEEL_PLANT_COLUMNS)
    capacity = pd.read_excel(RAW_STEEL, sheet_name="Plant capacities and status", usecols=STEEL_CAPACITY_COLUMNS)
    steel = plants.merge(capacity, on="GEM plant ID", how="left")
    return to_point_gdf(steel[steel["Country/area"].isin(ASEAN_NAMES)])


def load_chemical():
    chemical = pd.read_excel(RAW_CHEMICAL, sheet_name="Plant data", usecols=CHEMICAL_COLUMNS)
    return to_point_gdf(chemical[chemical["Country/area"].isin(ASEAN_NAMES)])


def load_cement():
    cement = pd.read_excel(RAW_CEMENT, sheet_name="Plant Data", usecols=CEMENT_COLUMNS)
    return to_point_gdf(cement[cement["Country/Area"].isin(ASEAN_NAMES)])


def load_ports():
    ports = gpd.read_file(RAW_PORTS)
    return ports[ports["Country"].isin(ASEAN_NAMES)].copy()


if __name__ == "__main__":
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    layers = {"steel": load_steel(), "chemical": load_chemical(), "cement": load_cement(), "ports": load_ports()}

    with pd.ExcelWriter(INDUSTRY, engine="openpyxl") as writer:
        for sheet, layer in layers.items():
            pd.DataFrame(layer).assign(geometry=layer.geometry.to_wkt(rounding_precision=-1)).to_excel(writer, sheet_name=sheet, index=False)

    print(f"Saved {INDUSTRY.name}: " + ", ".join(f"{k} {len(v):,}" for k, v in layers.items()))
