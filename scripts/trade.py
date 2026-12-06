"""Bilateral trade matrices and ammonia shipping costs (Figures 9 and 10)."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from scripts.common import ASEAN_ISO2, SEA_ROUTE_COUNTRIES
from scripts.plotting import save_figure

TRADE_ASEAN_ORDER = ["SG", "MY", "TH", "ID", "PH", "MM", "BN", "KH", "VN", "LA", "TL"]
TRADE_GROUP_COLORS = {
    ("ASEAN", "ASEAN"):         "#2B6CB0",
    ("ASEAN", "non-ASEAN"):     "#E07B39",
    ("non-ASEAN", "ASEAN"):     "#3A9D5D",
    ("non-ASEAN", "non-ASEAN"): "#8E5EA2",
}
SHIP_COST_USD_PER_KG_KM = 3.60e-6   # liquid ammonia shipping only (Schuler et al., 2024)


# ---------------------------------------------------------------------------
# Bilateral trade
# ---------------------------------------------------------------------------
def _format_billion(value):
    billion = value / 1e9
    return f"{billion:.0f}" if billion >= 10 else f"{billion:.1f}"


def plot_trade_bubble_matrix(trade, value_column, title, filename,
                             size_edges_b=(0, 1, 5, 10, 50, np.inf), size_range=(10, 450), label_min_b=1.0):
    """Reporter-partner bubble matrix; returns the data shown in the figure."""
    pivot = trade.pivot_table(index="reporterISO", columns="partnerISO", values=value_column, aggfunc="sum")
    pivot = pivot.where(pivot > 0)

    # Identical order on both axes: ASEAN in a fixed order, then partners by combined trade value
    reporter_totals, partner_totals = pivot.sum(axis=1), pivot.sum(axis=0)
    countries = reporter_totals.index.union(partner_totals.index)
    combined = (reporter_totals.reindex(countries, fill_value=0)
                + partner_totals.reindex(countries, fill_value=0))
    asean = [c for c in TRADE_ASEAN_ORDER if c in countries]
    others = combined[~combined.index.isin(TRADE_ASEAN_ORDER)].sort_values(ascending=False).index.tolist()
    order = asean + others
    n_asean, n = len(asean), len(order)
    pivot = pivot.reindex(index=order, columns=order)

    xx, yy = np.meshgrid(np.arange(n), np.arange(n))
    values = pivot.to_numpy().ravel()
    valid = np.isfinite(values)
    x, y, values = xx.ravel()[valid], yy.ravel()[valid], values[valid]

    edges = np.array(size_edges_b, dtype=float) * 1e9
    k = len(edges) - 1
    size_class = np.clip(np.digitize(values, edges[1:-1], right=False), 0, k - 1)
    class_area = np.linspace(size_range[0], size_range[1], k)
    sizes = class_area[size_class]

    def class_label(i):
        lo, hi = size_edges_b[i], size_edges_b[i + 1]
        if lo == 0:
            return f"< {hi:g}B"
        if np.isinf(hi):
            return f"> {lo:g}B"
        return f"{lo:g}–{hi:g}B"

    is_export = value_column == "Exports"
    reporter_in_asean, partner_in_asean = y < n_asean, x < n_asean
    origin, destination = ((reporter_in_asean, partner_in_asean) if is_export
                           else (partner_in_asean, reporter_in_asean))
    group_name = lambda inside: "ASEAN" if inside else "non-ASEAN"
    groups = [(group_name(a), group_name(b)) for a, b in zip(origin, destination)]
    colors = [TRADE_GROUP_COLORS[g] for g in groups]

    table = pd.DataFrame({
        "measure": value_column,
        "reporter": [order[i] for i in y],
        "partner": [order[j] for j in x],
        "reporter_group": np.where(reporter_in_asean, "ASEAN", "non-ASEAN"),
        "partner_group": np.where(partner_in_asean, "ASEAN", "non-ASEAN"),
        "flow_from": [g[0] for g in groups],
        "flow_to": [g[1] for g in groups],
        "value_usd": values,
        "value_usd_billion": np.round(values / 1e9, 3),
        "size_class": [class_label(i) for i in size_class],
        "labelled_in_figure": values > label_min_b * 1e9,
    }).sort_values("value_usd", ascending=False)

    # Larger bubbles first so that smaller ones remain visible
    draw_order = np.argsort(-values)
    x, y, values, sizes = x[draw_order], y[draw_order], values[draw_order], sizes[draw_order]
    colors = [colors[i] for i in draw_order]
    groups = [groups[i] for i in draw_order]

    fig, ax = plt.subplots(figsize=(max(5, 0.30 * n + 2.5), max(4, 0.30 * n + 1.2)))
    ax.add_patch(Rectangle((-0.5, -0.5), n_asean, n_asean, facecolor="#eeeeee", edgecolor="none", zorder=0))
    ax.scatter(x, y, s=sizes, c=colors, alpha=0.85, edgecolors="black", linewidths=0.3, zorder=3)
    for xi, yi, value in zip(x, y, values):
        if value > label_min_b * 1e9:
            ax.text(xi, yi, _format_billion(value), ha="center", va="center", fontsize=4,
                    color="black", fontweight="bold", zorder=4)

    ax.axvline(n_asean - 0.5, color="black", lw=0.9, ls="--", zorder=2)
    ax.axhline(n_asean - 0.5, color="black", lw=0.9, ls="--", zorder=2)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xticks(range(n))
    ax.set_xticklabels(order, rotation=90, fontsize=6)
    ax.set_yticks(range(n))
    ax.set_yticklabels(order, fontsize=6)
    ax.grid(alpha=0.2, zorder=1)
    ax.set_axisbelow(True)
    ax.set_xlabel("Partner country", fontsize=9)
    ax.set_ylabel("Reporter country", fontsize=9)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)

    size_handles = [ax.scatter([], [], s=class_area[i], color="lightgray", edgecolors="black", linewidths=0.3)
                    for i in range(k)]
    size_legend = ax.legend(size_handles, [class_label(i) for i in range(k)],
                            title=f"{value_column}\n(US$ billion)", fontsize=8, title_fontsize=8.5,
                            loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=True, labelspacing=1.5,
                            borderpad=0.9, handletextpad=1.2)
    ax.add_artist(size_legend)

    fig.canvas.draw()
    box = size_legend.get_window_extent().transformed(ax.transAxes.inverted())
    present = [g for g in TRADE_GROUP_COLORS if g in set(groups)]
    group_handles = [Line2D([0], [0], marker="o", linestyle="None", markersize=7,
                            markerfacecolor=TRADE_GROUP_COLORS[g], markeredgecolor="black", markeredgewidth=0.3)
                     for g in present]
    ax.legend(group_handles, [f"{a} → {b}" for a, b in present], title="Trade flow", fontsize=8,
              title_fontsize=8.5, loc="upper left", bbox_to_anchor=(1.02, box.y0 - 0.04),
              frameon=True, borderpad=0.9, labelspacing=0.9)

    fig.tight_layout()
    save_figure(fig, filename, dpi=900)
    return table


# ---------------------------------------------------------------------------
# Ammonia shipping cost
# ---------------------------------------------------------------------------
def distance_matrix(routes, statistic):
    """Exporter-importer sea distance (km); same-country pairs are zero."""
    return (routes.pivot_table(index="exporter", columns="importer", values="sea_distance_km", aggfunc=statistic)
            .reindex(index=SEA_ROUTE_COUNTRIES, columns=SEA_ROUTE_COUNTRIES)
            .fillna(0))


def plot_shipping_cost_panels(matrices, suptitle, filename, cmap="cividis", figsize=(18, 8),
                              annot_size=9, tick_size=10, label_size=12, title_size=14):
    """Shipping cost heatmaps (USD/t LNH3) with a shared horizontal colour bar."""
    def asean_first(labels):
        labels = sorted(labels)
        asean = [c for c in labels if c in ASEAN_ISO2]
        return asean + [c for c in labels if c not in ASEAN_ISO2], len(asean)

    costs = []
    for title, matrix in matrices:
        cost = matrix.replace(0, np.nan) * SHIP_COST_USD_PER_KG_KM * 1000
        rows, n_asean_rows = asean_first(cost.index)
        cols, n_asean_cols = asean_first(cost.columns)
        costs.append((title, cost.loc[rows, cols]))
    n_rows, n_cols = len(rows), len(cols)
    vmin = min(np.nanmin(c.values) for _, c in costs)
    vmax = max(np.nanmax(c.values) for _, c in costs)

    fig, axes = plt.subplots(1, len(costs), figsize=figsize, sharey=True, gridspec_kw={"wspace": 0.04})
    for i, (ax, (title, cost)) in enumerate(zip(axes, costs)):
        sns.heatmap(cost, cmap=cmap, ax=ax, vmin=vmin, vmax=vmax, annot=True, fmt=".0f",
                    annot_kws={"size": annot_size}, cbar=False, linewidths=0.4, linecolor="white",
                    mask=cost.isna(), square=True)
        ax.axvline(n_asean_cols, color="black", lw=1.0, ls="--")
        ax.axhline(n_asean_rows, color="black", lw=1.0, ls="--")
        ax.add_patch(Rectangle((0, 0), n_cols, n_rows, fill=False, edgecolor="black", lw=1.2,
                               clip_on=False, zorder=5))
        ax.set_title(title, fontsize=title_size, fontweight="bold", pad=10)
        ax.set_xlabel("Importer", fontsize=label_size)
        ax.set_ylabel("Exporter" if i == 0 else "", fontsize=label_size)
        ax.tick_params(axis="x", labelsize=tick_size, rotation=0)
        ax.tick_params(axis="y", labelsize=tick_size, rotation=0, labelleft=(i == 0))

    fig.suptitle(suptitle, fontsize=title_size + 2, fontweight="bold")
    fig.subplots_adjust(left=0.05, right=0.99, top=0.88, bottom=0.2, wspace=0.04)
    first, last = axes[0].get_position(), axes[-1].get_position()
    width = (last.x1 - first.x0) * 0.45
    cax = fig.add_axes([first.x0 + ((last.x1 - first.x0) - width) / 2, 0.08, width, 0.025])
    mappable = plt.cm.ScalarMappable(norm=plt.Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
    cbar = fig.colorbar(mappable, cax=cax, orientation="horizontal")
    cbar.set_label("Shipping cost (USD/t LNH$_3$)", fontsize=label_size)
    cbar.ax.tick_params(labelsize=tick_size)
    save_figure(fig, filename, dpi=600)


def shipping_cost_statistics(routes):
    """Distance and shipping-cost statistics for each exporter-importer pair."""
    grouped = routes.groupby(["exporter", "importer"])
    stats = grouped["sea_distance_km"].agg(n_routes="size", min_km="min", mean_km="mean", median_km="median",
                                           max_km="max", std_km="std").reset_index()
    stats = stats.merge(grouped["floor_applied"].sum().rename("n_floor_applied").reset_index(),
                        on=["exporter", "importer"], how="left")
    for statistic in ["min", "mean", "median", "max", "std"]:
        stats[f"{statistic}_cost_usd_per_kg"] = stats[f"{statistic}_km"] * SHIP_COST_USD_PER_KG_KM
        stats[f"{statistic}_cost_usd_per_t"] = stats[f"{statistic}_cost_usd_per_kg"] * 1000
    stats["cost_rate_usd_per_kg_km"] = SHIP_COST_USD_PER_KG_KM

    stats["exporter_group"] = np.where(stats["exporter"].isin(ASEAN_ISO2), "ASEAN", "non-ASEAN")
    stats["importer_group"] = np.where(stats["importer"].isin(ASEAN_ISO2), "ASEAN", "non-ASEAN")
    stats["flow_group"] = stats["exporter_group"] + " → " + stats["importer_group"]
    return stats.sort_values(["flow_group", "exporter", "importer"]).reset_index(drop=True)
