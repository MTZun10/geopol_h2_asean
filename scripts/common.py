"""Repository paths, study-area definitions and shared helper functions."""

from pathlib import Path

import numpy as np
import pycountry

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
RESULTS_DIR = REPO_ROOT / "data" / "results"
FIGURES_DIR = REPO_ROOT / "figures"

# Raw inputs
RAW_SITES = RAW_DIR / "asean_data.parquet"
RAW_COUNTRY_SHAPES = RAW_DIR / "country_shapes.parquet"
RAW_NGFS = RAW_DIR / "Downscaled_REMIND-MAgPIE 3.3-4.8_data.xlsx"
RAW_EXPORT_FOCUS = RAW_DIR / "h2_export_summary.csv"
RAW_STEEL = RAW_DIR / "Plant-level-data-Global-Iron-and-Steel-Tracker-March-2026-V1.xlsx"
RAW_CHEMICAL = RAW_DIR / "Plant-level-data-Global-Chemicals-Inventory-November-2025-V1.xlsx"
RAW_CEMENT = RAW_DIR / "Global-Cement-and-Concrete-Tracker_July-2025.xlsx"
RAW_PORTS = RAW_DIR / "attributed_ports.geojson"
RAW_TRADE = RAW_DIR / "TradeData_9_2_2026_16_44_59.csv"

# Processed inputs to the analysis notebook
SITES = PROCESSED_DIR / "sites_study_area.parquet"
BOUNDARIES = PROCESSED_DIR / "country_boundaries_study_area.parquet"
INDUSTRY = PROCESSED_DIR / "industry_asean.xlsx"
H2_DEMAND = PROCESSED_DIR / "h2_demand_2050.csv"
EXPORT_FOCUS = PROCESSED_DIR / "h2_export_focus.csv"
TRADE = PROCESSED_DIR / "bilateral_trade.csv"
SEA_ROUTES = PROCESSED_DIR / "searoutes_selected.parquet"

# ---------------------------------------------------------------------------
# Study area
# ---------------------------------------------------------------------------
ASEAN_ISO2 = ["ID", "BN", "KH", "LA", "MY", "MM", "PH", "SG", "TH", "TL", "VN"]
PARTNER_ISO2 = ["KR", "JP", "AU", "CN", "IN"]
STUDY_ISO2 = ASEAN_ISO2 + PARTNER_ISO2

# Coastal study countries used for maritime routing (Laos is landlocked)
SEA_ROUTE_COUNTRIES = ["ID", "BN", "KH", "MY", "MM", "PH", "SG", "TH", "TL", "VN", "CN", "JP", "KR", "IN", "AU"]

# Country names as written in the Global Energy Monitor trackers and the ports dataset
ASEAN_NAMES = [
    "Indonesia", "Brunei", "Cambodia", "Laos", "Malaysia", "Myanmar",
    "Philippines", "Singapore", "Thailand", "Timor-Leste", "Vietnam",
]

# Short names used in figure labels
COUNTRY_SHORT_NAMES = {
    "TL": "Timor-Leste",
    "KR": "South Korea",
    "LA": "Laos",
    "VN": "Vietnam",
    "BN": "Brunei",
    "MM": "Myanmar",
}

# ---------------------------------------------------------------------------
# Levelised cost of hydrogen (USD/kg)
# ---------------------------------------------------------------------------
LCOH_BINS = [0, 2, 3, 4, 5, np.inf]
LCOH_LABELS = ["<2", "2–3", "3–4", "4–5", ">5"]

# Hazard and conflict indicator classes used to screen sites
RISK_COLUMNS = ["bws_label", "drr_label", "rfr_label", "cfr_label", "CON_label", "pga_label"]

EARTH_RADIUS_KM = 6371.0088


# ---------------------------------------------------------------------------
# Country codes
# ---------------------------------------------------------------------------
def iso2_to_name(code):
    """ISO 3166-1 alpha-2 code to a short country name."""
    code = str(code).strip().upper()
    if code in COUNTRY_SHORT_NAMES:
        return COUNTRY_SHORT_NAMES[code]
    country = pycountry.countries.get(alpha_2=code)
    return country.name if country else code


def name_to_iso2(name):
    """Exact lookup of a country name, alpha-2 or alpha-3 code; None if not found."""
    try:
        return pycountry.countries.lookup(name).alpha_2
    except LookupError:
        return None


def iso3_to_iso2(code):
    country = pycountry.countries.get(alpha_3=code)
    return country.alpha_2 if country else code


def haversine_km(lon1, lat1, lon2, lat2):
    """Great-circle distance in kilometres."""
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return EARTH_RADIUS_KM * 2 * np.arcsin(np.sqrt(a))
