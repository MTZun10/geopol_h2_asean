"""Compute port-to-port maritime distances between the coastal study countries.

Input:  data/raw/attributed_ports.geojson
Output: data/processed/searoutes_selected.parquet

Routing uses the searoute package. Distances are bounded below by the great-circle distance.
"""

import unicodedata

import geopandas as gpd
import numpy as np
import pandas as pd
import pycountry
import searoute as sr
from tqdm import tqdm

from scripts.common import PROCESSED_DIR, RAW_PORTS, SEA_ROUTE_COUNTRIES, SEA_ROUTES, haversine_km

PORT_FUNCTION = "1"                                            # UN/LOCODE function code 1 = port
PORT_STATUSES = ["AA", "AC", "AF", "AI", "AS", "RL"]           # approved or recognised locations

# Locations added where the ports dataset lacks a suitable seaport (approximate coordinates)
PORT_MUARA = {"iso_a2": "BN", "LOCODE": "BNMUA", "Name": "Muara", "lon": 115.07, "lat": 5.02}
PORT_PHUKET = {"iso_a2": "TH", "LOCODE": "THHKT", "Name": "Phuket", "lon": 98.42, "lat": 7.83}   # Andaman Sea coast


def fuzzy_name_to_iso2(name):
    """Fuzzy country-name lookup for ports without a UN/LOCODE."""
    if pd.isna(name):
        return None
    name = str(name).replace("�", "")
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("utf-8")
    name = " ".join(name.split()).strip()
    aliases = {"Cte d'Ivoire": "Cote d'Ivoire", "Curaao": "Curacao", "Turkey": "Türkiye"}
    name = aliases.get(name, name)
    try:
        return pycountry.countries.search_fuzzy(name)[0].alpha_2
    except LookupError:
        return None


def select_ports():
    ports = gpd.read_file(RAW_PORTS)
    ports = ports[ports["Function"].str.contains(PORT_FUNCTION, na=False)]
    ports = ports[ports["Status"].isin(PORT_STATUSES)]

    # Country from the first two letters of the UN/LOCODE, with a name lookup as fallback
    ports["iso_a2"] = ports["LOCODE"].astype("string").str.strip().str[:2].str.upper()
    no_code = ports["iso_a2"].isna() | (ports["iso_a2"].str.len() != 2)
    ports.loc[no_code, "iso_a2"] = ports.loc[no_code, "Country"].apply(fuzzy_name_to_iso2)

    ports = ports[ports["iso_a2"].isin(SEA_ROUTE_COUNTRIES)].copy()
    ports["lon"] = ports.geometry.x
    ports["lat"] = ports.geometry.y
    ports = ports[["iso_a2", "LOCODE", "Name", "lon", "lat"]].drop_duplicates().copy()

    # Ports without a LOCODE receive a name-based key so that they remain distinct
    missing = ports["LOCODE"].isna() | (ports["LOCODE"].astype("string").str.strip() == "")
    ports.loc[missing, "LOCODE"] = ports.loc[missing, "iso_a2"] + "_" + ports.loc[missing, "Name"].astype(str)

    manual = []
    if "BN" not in set(ports["iso_a2"]):
        manual.append(PORT_MUARA)
    if PORT_PHUKET["LOCODE"] not in set(ports["LOCODE"]):
        manual.append(PORT_PHUKET)
    if manual:
        ports = pd.concat([ports, pd.DataFrame(manual)], ignore_index=True)

    counts = ports["iso_a2"].value_counts().reindex(SEA_ROUTE_COUNTRIES).fillna(0).astype(int)
    print("Ports per country:", counts.to_dict())
    return ports


def sea_distance_km(row):
    try:
        route = sr.searoute(origin=[row["export_lon"], row["export_lat"]],
                            destination=[row["import_lon"], row["import_lat"]], units="km")
        return route["properties"]["length"]
    except Exception:
        return np.nan


def compute_sea_routes(ports):
    """Route each unordered country pair once, then mirror to obtain both directions."""
    def prefixed(side, country_col):
        return ports.rename(columns={"iso_a2": country_col, "LOCODE": f"{side}_locode", "Name": f"{side}_port",
                                     "lon": f"{side}_lon", "lat": f"{side}_lat"})

    pairs = prefixed("export", "exporter").merge(prefixed("import", "importer"), how="cross")
    pairs = pairs[pairs["exporter"] < pairs["importer"]].copy()

    tqdm.pandas(desc="Routing port pairs")
    pairs["sea_distance_km_raw"] = pairs.progress_apply(sea_distance_km, axis=1)

    pairs["gc_km"] = haversine_km(pairs["export_lon"], pairs["export_lat"], pairs["import_lon"], pairs["import_lat"])
    pairs["floor_applied"] = pairs["sea_distance_km_raw"] < pairs["gc_km"] - 1      # 1 km tolerance
    pairs["sea_distance_km"] = pairs[["sea_distance_km_raw", "gc_km"]].max(axis=1)

    swap = {}
    for a, b in [("exporter", "importer"), ("export_locode", "import_locode"), ("export_port", "import_port"),
                 ("export_lon", "import_lon"), ("export_lat", "import_lat")]:
        swap[a], swap[b] = b, a
    return pd.concat([pairs, pairs.rename(columns=swap)[pairs.columns]], ignore_index=True)


if __name__ == "__main__":
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    routes = compute_sea_routes(select_ports())
    routes.to_parquet(SEA_ROUTES, index=False)
    print(f"Saved {SEA_ROUTES.name}: {len(routes):,} port pairs; "
          f"{int(routes['floor_applied'].sum())} raised to the great-circle distance")
