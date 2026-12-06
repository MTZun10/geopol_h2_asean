"""Supply-demand matching against 2050 hydrogen demand (Figure 5)."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from scripts.common import LCOH_LABELS
from scripts.plotting import save_figure, set_symlog_pow10_xaxis

LCOH_CUTOFF_BINS = {
    2: (["<2"], "LCOH < 2"),
    3: (["<2", "2–3"], "LCOH < 3"),
}
DEMAND_SCENARIOS = ["Below 2°C", "Current Policies", "NDCs", "Net Zero 2050"]
DEMAND_MARKERS = {"Below 2°C": "o", "Current Policies": "^", "NDCs": "P", "Net Zero 2050": "*"}
EXPORT_FOCUS_TAGS = {"Export focus": "E", "Domestic focus": "D", "Both": "B"}
STATUS_COLORS = {"No demand value": "black", "Meets demand": "#2B6CB0", "Deficit": "#C04A4A"}
LCOH_BIN_COLORS = [plt.get_cmap("viridis")(v) for v in np.linspace(0.15, 0.85, len(LCOH_LABELS))]


def country_label_with_tag(iso2, export_focus):
    """Country code with a superscript for its hydrogen-strategy orientation (E, D or B)."""
    tag = EXPORT_FOCUS_TAGS.get(export_focus.get(iso2))
    return rf"{iso2}$^{{\mathrm{{{tag}}}}}$" if tag else iso2


def supply_demand_case(sites, h2_demand, countries, bin_column, cutoff):
    """Supply by LCOH class and 2050 demand per country, sorted by total supply then maximum demand.

    h2_demand: 2050 demand (Mt/yr) indexed by country code, one column per scenario.
    countries: country codes included in the matching.
    """
    cutoff_bins, cutoff_label = LCOH_CUTOFF_BINS[cutoff]

    supply = sites.pivot_table(index="country_code", columns=bin_column, values="annual_h2_Mt",
                               aggfunc="sum", fill_value=0, observed=False)
    supply.columns = supply.columns.astype(str)
    supply = supply.reindex(index=countries, columns=LCOH_LABELS, fill_value=0).fillna(0.0)
    demand = h2_demand.reindex(countries)

    order = pd.DataFrame({
        "total_supply": supply.sum(axis=1),
        "max_demand": demand.max(axis=1).fillna(0.0),
    }).sort_values(["total_supply", "max_demand"]).index
    supply, demand = supply.loc[order], demand.loc[order]

    supply_below_cutoff = supply[cutoff_bins].sum(axis=1)
    demand_nz = demand["Net Zero 2050"]
    has_demand = demand_nz.notna()
    status = np.select([~has_demand, supply_below_cutoff >= demand_nz.fillna(0.0)],
                       ["No demand value", "Meets demand"], default="Deficit")

    return dict(supply=supply, demand=demand, supply_below_cutoff=supply_below_cutoff, demand_nz=demand_nz,
                has_demand=has_demand, status=status, cutoff_label=cutoff_label)


def supply_demand_table(case, export_focus, risk_case, bin_column):
    """Figure data, one row per country (plot_order 0 = bottom of the figure)."""
    supply, demand = case["supply"], case["demand"]
    table = pd.DataFrame(index=pd.Index(supply.index, name="country_code"))
    table["export_focus"] = [export_focus.get(c) for c in supply.index]
    for b in LCOH_LABELS:
        table[f"supply_{b}_Mt"] = supply[b]
    table["supply_total_Mt"] = supply.sum(axis=1)
    table[f"supply_{case['cutoff_label'].replace(' ', '')}_Mt"] = case["supply_below_cutoff"]
    for scenario in DEMAND_SCENARIOS:
        table[f"demand_{scenario}_Mt"] = demand[scenario]
    table["status_NetZero2050"] = case["status"]
    table["balance_NetZero2050_Mt"] = np.where(case["has_demand"],
                                               case["supply_below_cutoff"] - case["demand_nz"], np.nan)
    table["plot_order"] = np.arange(len(table))

    table.insert(0, "lcoh_basis", "CRP-adjusted" if bin_column == "lcoh_bin_crp" else "Normal")
    table.insert(0, "cutoff", case["cutoff_label"])
    table.insert(0, "risk_case", risk_case)
    return table.reset_index()


def plot_supply_demand(case, export_focus, filename):
    """Stacked supply by LCOH class with 2050 demand markers; label colour = Net Zero 2050 status."""
    supply, demand = case["supply"], case["demand"]
    n = len(supply)
    y = np.arange(n)

    fig, ax = plt.subplots(figsize=(4, max(7.5, 0.22 * n)), constrained_layout=True)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.grid(True, axis="both", which="major", linewidth=0.6, alpha=0.25)

    left = np.zeros(n)
    for b, color in zip(LCOH_LABELS, LCOH_BIN_COLORS):
        values = supply[b].to_numpy(dtype=float)
        ax.barh(y, values, left=left, height=0.82, color=color, edgecolor="white", linewidth=0.6, zorder=2)
        left += values

    for scenario in DEMAND_SCENARIOS:
        x = demand[scenario].to_numpy(dtype=float)
        mask = np.isfinite(x) & (x >= 0)
        ax.scatter(x[mask], y[mask], marker=DEMAND_MARKERS[scenario], s=50, facecolors="white",
                   edgecolors="black", linewidths=0.8, zorder=5)

    ax.set_yticks(y)
    ax.set_yticklabels([country_label_with_tag(c, export_focus) for c in supply.index])
    ax.tick_params(axis="y", length=0, labelsize=8)
    ax.set_ylim(-0.5, n - 0.5)
    for tick, status in zip(ax.get_yticklabels(), case["status"]):
        tick.set_color(STATUS_COLORS[status])

    xmax = max(float(supply.sum(axis=1).max()), float(np.nanmax(demand.to_numpy(dtype=float))), 1.0)
    ax.set_xlabel("Production Potential (Mt/year)")
    set_symlog_pow10_xaxis(ax, xmax)
    ax.set_xlim(0, xmax * 1.35)
    ax.margins(x=0, y=0)

    bin_handles = [Patch(facecolor=c, edgecolor="white", linewidth=0.6, label=b)
                   for b, c in zip(LCOH_LABELS, LCOH_BIN_COLORS)]
    marker_handles = [Line2D([0], [0], marker=DEMAND_MARKERS[s], linestyle="None", markerfacecolor="white",
                             markeredgecolor="black", markeredgewidth=1.2, markersize=7, label=s)
                      for s in DEMAND_SCENARIOS]
    ax.add_artist(ax.legend(handles=bin_handles, title="LCOH (USD/kg)", loc="lower right",
                            bbox_to_anchor=(1.0, 0.22), fontsize=10, title_fontsize=11, frameon=True))
    ax.legend(handles=marker_handles, title="Demand scenarios", loc="lower right",
              bbox_to_anchor=(1.0, 0.0), fontsize=10, title_fontsize=11, frameon=True)
    save_figure(fig, filename, dpi=900)
