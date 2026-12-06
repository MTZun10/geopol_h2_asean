"""Distances from hydrogen sites to industrial plants and ports (Figure 8)."""

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.neighbors import BallTree

from scripts.common import EARTH_RADIUS_KM, LCOH_LABELS
from scripts.plotting import save_figure, trim_upper

DISTANCE_TARGETS = {   # distance column -> (label, file tag)
    "dist_steel_km":    ("Steel plant",    "steel"),
    "dist_chemical_km": ("Chemical plant", "chemical"),
    "dist_cement_km":   ("Cement plant",   "cement"),
    "dist_port_km":     ("Port",           "port"),
}
DISTANCE_STATISTICS = ["n", "mean", "std", "min", "p25", "median", "p75", "p90", "max", "h2_weighted_mean"]
DISTANCE_PLOT_QUANTILE = 0.9999


def to_lonlat(gdf):
    """Longitude/latitude array; polygons are represented by their equal-area centroid."""
    if (gdf.geom_type == "Point").all():
        points = gdf.to_crs("EPSG:4326").geometry
    else:
        points = gpd.GeoSeries(gdf.to_crs("EPSG:6933").geometry.centroid, crs="EPSG:6933").to_crs("EPSG:4326")
    return np.column_stack([points.x.values, points.y.values])


def nearest_km(site_xy, target_xy):
    """Great-circle distance (km) to the nearest target and the target's positional index."""
    valid_sites = np.isfinite(site_xy).all(axis=1)
    valid_targets = np.isfinite(target_xy).all(axis=1)

    distance = np.full(len(site_xy), np.nan)
    index = np.full(len(site_xy), -1)
    tree = BallTree(np.radians(target_xy[valid_targets][:, ::-1]), metric="haversine")
    d, i = tree.query(np.radians(site_xy[valid_sites][:, ::-1]), k=1)
    distance[valid_sites] = d[:, 0] * EARTH_RADIUS_KM
    index[valid_sites] = np.flatnonzero(valid_targets)[i[:, 0]]
    return distance, index


def compute_site_distances(sites, targets):
    """Distance from each site to the nearest target of each type and to the nearest plant of any type.

    targets: {key: (GeoDataFrame, name column or None)}; the key "port" is excluded from "any plant".
    """
    has_geometry = ~(sites.geometry.isna() | sites.geometry.is_empty)
    print(f"Sites without geometry: {(~has_geometry).sum()}")
    out = sites[has_geometry].reset_index(drop=True)
    site_xy = to_lonlat(out)

    plant_xy, plant_names = [], []
    for key, (target, name_column) in targets.items():
        target_xy = to_lonlat(target)
        distance, index = nearest_km(site_xy, target_xy)
        out[f"dist_{key}_km"] = distance
        if name_column:
            out[f"nearest_{key}"] = np.where(index >= 0, target[name_column].to_numpy()[index], None)
        if key != "port":
            plant_xy.append(target_xy)
            plant_names.append(target[name_column].to_numpy())

    distance, index = nearest_km(site_xy, np.vstack(plant_xy))
    out["dist_any_plant_km"] = distance
    out["nearest_any_plant"] = np.where(index >= 0, np.concatenate(plant_names)[index], None)
    return out


def distance_statistics(sites, countries):
    """Distance statistics by country and LCOH class; one column per target and statistic.

    countries: output of plotting.country_style (row order and display names).
    """
    long = sites[["country_code", "lcoh_bin", "annual_h2_Mt", *DISTANCE_TARGETS]].melt(
        id_vars=["country_code", "lcoh_bin", "annual_h2_Mt"], var_name="target", value_name="distance_km")
    long["target"] = long["target"].map({k: v[0] for k, v in DISTANCE_TARGETS.items()})
    long = long.dropna(subset=["distance_km", "lcoh_bin"])
    long["w"] = long["annual_h2_Mt"].fillna(0)
    long["wx"] = long["distance_km"] * long["w"]

    g = long.groupby(["country_code", "lcoh_bin", "target"], observed=True)
    stats = pd.DataFrame({
        "n": g["distance_km"].size(),
        "mean": g["distance_km"].mean(),
        "std": g["distance_km"].std(),
        "min": g["distance_km"].min(),
        "p25": g["distance_km"].quantile(0.25),
        "median": g["distance_km"].median(),
        "p75": g["distance_km"].quantile(0.75),
        "p90": g["distance_km"].quantile(0.90),
        "max": g["distance_km"].max(),
        "wx": g["wx"].sum(),
        "w": g["w"].sum(),
    })
    stats["h2_weighted_mean"] = np.where(stats["w"] > 0, stats["wx"] / stats["w"], np.nan)

    wide = stats[DISTANCE_STATISTICS].unstack("target")
    wide.columns = [f"{t.lower().replace(' ', '_')}_{stat}" for stat, t in wide.columns]
    wide = wide[sorted(wide.columns,
                       key=lambda c: next(i for i, s in enumerate(DISTANCE_STATISTICS) if c.endswith("_" + s)))]

    wide = wide.reindex(pd.MultiIndex.from_product([countries["order"], LCOH_LABELS],
                                                   names=["country_code", "lcoh_bin"]))
    count_columns = [c for c in wide.columns if c.endswith("_n")]
    wide[count_columns] = wide[count_columns].fillna(0).astype(int)
    wide.insert(0, "country", wide.index.get_level_values("country_code").map(countries["names"]))
    return wide


def plot_distance_by_lcoh_class(sites, column, label, filename, countries):
    order, names, palette = countries["order"], countries["names"], countries["palette"]
    data = sites[["country_code", "lcoh_bin", column]].dropna()
    data = data[data["country_code"].isin(order)]
    data = trim_upper(data, column, DISTANCE_PLOT_QUANTILE)

    # Panels only for LCOH classes that contain sites (no ASEAN site falls below 2 or above 5 USD/kg)
    lcoh_classes = [c for c in LCOH_LABELS if (data["lcoh_bin"] == c).any()]
    fig, axes = plt.subplots(1, len(lcoh_classes), figsize=(3.0 * len(lcoh_classes), 3.2),
                             sharey=True, constrained_layout=True, squeeze=False)
    axes = axes[0]
    for ax, lcoh_class in zip(axes, lcoh_classes):
        subset = data[data["lcoh_bin"] == lcoh_class]
        sns.boxplot(data=subset, x="country_code", y=column, hue="country_code", order=order,
                    palette=palette, fliersize=1, linewidth=0.7, legend=False, ax=ax)
        ax.set_title(f"LCOH {lcoh_class} USD/kg", fontsize=10, fontweight="bold")
        ax.set_xlabel("Country", fontsize=9)
        ax.set_ylabel(f"Distance to {label.lower()} (km)" if ax is axes[0] else "", fontsize=10)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([names[c] for c in order], rotation=90, ha="center")
        ax.tick_params(axis="both", which="major", labelsize=8)
        ax.grid(alpha=0.2)

    axes[0].set_ylim(0, data[column].max() * 1.05)
    save_figure(fig, filename, dpi=900)
