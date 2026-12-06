"""LCOH maps, distributions, supply curve and hazard screening (Figures 1-4 and 7)."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MultipleLocator

from scripts.common import RISK_COLUMNS
from scripts.plotting import save_figure, set_symlog_pow10_xaxis, style_map_axes, trim_upper

# Hazard and conflict screening: sites in these classes are excluded from resilient supply
HIGH_RISK_LEVELS = ["High", "Very High"]

# LCOH distributions: upper quantile retained per country
LCOH_PLOT_QUANTILE = 0.9

MAP_OVERLAY_STYLES = {
    "cement":   dict(label="Cement plants",   color="#d95f02", marker="o", markersize=12, edgecolor="black", alpha=0.9,  legend_size=6, zorder=3),
    "steel":    dict(label="Steel plants",    color="#7570b3", marker="^", markersize=14, edgecolor="black", alpha=0.9,  legend_size=6, zorder=4),
    "chemical": dict(label="Chemical plants", color="#1b9e77", marker="s", markersize=12, edgecolor="black", alpha=0.9,  legend_size=6, zorder=5),
    "port":     dict(label="Ports",           color="black",   marker="*", markersize=16, edgecolor="white", alpha=0.95, legend_size=8, zorder=6),
}


def drop_high_risk(sites, levels=HIGH_RISK_LEVELS, risk_columns=RISK_COLUMNS):
    """Sites without any hazard or conflict class in `levels`."""
    return sites[~sites[risk_columns].isin(levels).any(axis=1)].copy()


# ---------------------------------------------------------------------------
# Maps
# ---------------------------------------------------------------------------
def plot_lcoh_map(sites, base, column, filename, legend_title="LCOH (USD/kg)", cmap="viridis", figsize=(4, 3),
                  overlays=None, dpi=300):
    """Site-level map of `column` (Figure 1), with optional point layers (keys of MAP_OVERLAY_STYLES; Figure 7)."""
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    base.plot(ax=ax, color="lightgray", edgecolor="white", linewidth=0.3, zorder=0)
    sites.dropna(subset=[column]).plot(ax=ax, column=column, cmap=cmap, linewidth=0, edgecolor="none", legend=True,
                                       legend_kwds={"label": legend_title, "shrink": 0.8}, zorder=1)

    handles = []
    for key, layer in (overlays or {}).items():
        style = MAP_OVERLAY_STYLES[key]
        layer.to_crs(base.crs).plot(ax=ax, color=style["color"], markersize=style["markersize"],
                                    marker=style["marker"], edgecolor=style["edgecolor"], linewidth=0.3,
                                    alpha=style["alpha"], zorder=style["zorder"])
        handles.append(Line2D([0], [0], marker=style["marker"], color="w", markerfacecolor=style["color"],
                              markeredgecolor=style["edgecolor"], markersize=style["legend_size"],
                              label=style["label"]))
    if handles:
        ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=len(handles),
                  fontsize=6, frameon=True, borderaxespad=0.0)

    style_map_axes(ax)
    save_figure(fig, filename, dpi=dpi)


def plot_resilience_map(base, technical, resilient, filename, color="#636EFA", figsize=(4, 3)):
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    base.plot(ax=ax, color="lightgray", edgecolor="white", linewidth=0.3, zorder=0)
    technical.plot(ax=ax, color=color, edgecolor="none", linewidth=0, alpha=0.4, zorder=1)
    resilient.plot(ax=ax, color=color, edgecolor="none", linewidth=0.15, alpha=1, zorder=2)

    handles = [
        Patch(facecolor=color, edgecolor="none", linewidth=0.3, label="Resilient"),
        Patch(facecolor=color, edgecolor="none", alpha=0.22, label="Technical"),
        Patch(facecolor="lightgray", edgecolor="none", label="Not eligible"),
    ]
    ax.legend(handles=handles, loc="upper right", frameon=True, fontsize=7)
    style_map_axes(ax)
    ax.set_title("Technical vs Resilient Supply (Conservative scenario)", fontsize=9)
    save_figure(fig, filename, dpi=300)


# ---------------------------------------------------------------------------
# LCOH distributions and supply curve
# ---------------------------------------------------------------------------
def plot_lcoh_by_country(sites, column, filename, countries, figsize=(4, 2.5)):
    """Box plot of `column` per country; `countries` comes from plotting.country_style."""
    order, names, palette = countries["order"], countries["names"], countries["palette"]
    df = trim_upper(sites[["country_code", column]].dropna(), column, LCOH_PLOT_QUANTILE)
    df = df[df["country_code"].isin(order)]

    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    sns.boxplot(data=df, x="country_code", y=column, hue="country_code", order=order,
                palette=palette, fliersize=1, linewidth=0.7, legend=False, ax=ax)
    ax.set_xlabel("Country", fontsize=10)
    ax.set_ylabel("LCOH (US$/kg)", fontsize=10)
    ax.tick_params(axis="both", which="major", labelsize=8)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([names[c] for c in order], rotation=90, ha="center")
    ax.grid(alpha=0.2)
    save_figure(fig, filename, dpi=900)


def mean_lcoh_by_group(sites, group_column, group_order):
    means = {
        column: trim_upper(sites[[group_column, column]].dropna(), column, LCOH_PLOT_QUANTILE)
        .groupby(group_column, observed=True)[column].mean()
        for column in ["lcoh", "lcoh_crp"]
    }
    return pd.DataFrame(means).reindex(group_order).rename(columns=lambda c: "LCOH (US$/kg)")


def plot_supply_curve(sites, filename, max_lcoh=5.0, lcoh_step=0.01, figsize=(4, 2)):
    """Merit-order supply curve coloured by country; sites are aggregated into LCOH steps."""
    df = sites[["lcoh", "annual_h2_Mt", "country_code"]].replace([np.inf, -np.inf], np.nan).dropna()
    df = df[(df["lcoh"] <= max_lcoh) & (df["annual_h2_Mt"] > 0)].copy()

    order = df.groupby("country_code")["annual_h2_Mt"].sum().sort_values(ascending=False).index.tolist()
    tab20 = plt.get_cmap("tab20").colors
    colors = {c: tab20[i % len(tab20)] for i, c in enumerate(order)}

    df["lcoh_step"] = (df["lcoh"] / lcoh_step).round() * lcoh_step
    steps = (
        df.groupby(["lcoh_step", "country_code"], as_index=False)
        .agg(annual_h2_Mt=("annual_h2_Mt", "sum"), lcoh=("lcoh", "mean"))
        .sort_values("lcoh")
        .reset_index(drop=True)
    )
    steps["cumulative_h2_Mt"] = steps["annual_h2_Mt"].cumsum()
    x_left = steps["cumulative_h2_Mt"] - steps["annual_h2_Mt"]

    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    ax.bar(x_left.to_numpy(), steps["lcoh"].to_numpy(), width=steps["annual_h2_Mt"].to_numpy(),
           align="edge", color=steps["country_code"].map(colors).tolist(), edgecolor="none", rasterized=True)
    ax.yaxis.set_major_locator(MultipleLocator(1))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0f}"))
    ax.set_xlabel("Production Potential - Symlog Scale (Mt/year)", fontsize=8)
    ax.set_ylabel("LCOH (US$/kg)", fontsize=8)

    xmax = max(float(steps["cumulative_h2_Mt"].max()), 1)
    set_symlog_pow10_xaxis(ax, xmax)
    ax.set_xlim(0, xmax)
    ax.tick_params(axis="both", which="major", labelsize=7)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[c]) for c in order]
    ax.legend(handles, order, loc="upper center", frameon=True, ncol=5, fontsize=6)
    save_figure(fig, filename, dpi=300)
