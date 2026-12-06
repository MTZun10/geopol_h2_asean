"""Composition of the ASEAN industrial plant dataset (Figure 6)."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.common import ASEAN_NAMES
from scripts.plotting import save_figure

SECTOR_COLORS = {"Steel": "#4779AA", "Chemical": "#E29A4A", "Cement": "#5C9B80"}

INDUSTRY_FIGURE_RC = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
}


def combine_equipment(series):
    """Union of semicolon-separated equipment entries across all records of a plant."""
    items = {part.strip() for value in series.dropna().astype(str) for part in value.split(";")}
    return "; ".join(sorted(i for i in items if i))


def classify_steel(equipment):
    tokens = {t.strip().upper() for t in str(equipment).split(";") if t.strip()}
    groups = set()
    if tokens & {"BF", "BOF"}:
        groups.add("BF / BOF")
    for technology in ["EAF", "DRI", "IF"]:
        if technology in tokens:
            groups.add(technology)
    if len(groups) > 1:
        return "Mixed technologies"
    return next(iter(groups)) if groups else "Other / unspecified"


def summarize_industry(steel, chemical, cement):
    """Unique-plant counts by country and by technology, primary product and plant type."""
    steel_unique = steel.drop_duplicates("GEM plant ID")
    chemical_unique = chemical.drop_duplicates("GEM plant ID")
    cement_unique = cement.drop_duplicates("GEM Plant ID")

    by_country = pd.DataFrame({
        "Steel": steel_unique["Country/area"].value_counts(),
        "Chemical": chemical_unique["Country/area"].value_counts(),
        "Cement": cement_unique["Country/Area"].value_counts(),
    }).reindex(ASEAN_NAMES).fillna(0).astype(int)
    by_country["Total"] = by_country.sum(axis=1)
    by_country = by_country.sort_values("Total")

    steel_types = (
        steel.groupby("GEM plant ID")["Main production equipment"].apply(combine_equipment)
        .apply(classify_steel).value_counts().sort_values()
    )
    products = (chemical_unique["Primary products"].dropna().astype(str)
                .str.split(";").explode().str.strip().str.lower())
    chemical_types = products[products.ne("")].value_counts().sort_values()
    cement_types = (
        cement_unique["Plant type"].fillna("Unknown").astype(str).str.strip().str.capitalize()
        .value_counts().sort_values()
    )

    return dict(by_country=by_country, steel=steel_types, chemical=chemical_types, cement=cement_types,
                n={"Steel": len(steel_unique), "Chemical": len(chemical_unique), "Cement": len(cement_unique)})


def style_industry_axes(ax):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(0.8)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)


def horizontal_bar(ax, counts, color, title, xlabel):
    bars = ax.barh(counts.index, counts.values, height=0.65, color=color, edgecolor="white", linewidth=0.4)
    max_count = counts.max()
    ax.set_xlim(0, max_count * 1.22)
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_width() + max_count * 0.025, bar.get_y() + bar.get_height() / 2, f"{value:,}",
                ha="left", va="center", fontsize=8)
    ax.set_title(title, loc="left", fontweight="bold", pad=12)
    ax.set_xlabel(xlabel)
    style_industry_axes(ax)


def plot_industry_summary(summary, filename):
    by_country = summary["by_country"]

    with plt.rc_context(INDUSTRY_FIGURE_RC):
        fig = plt.figure(figsize=(12, 10))
        grid = fig.add_gridspec(nrows=2, ncols=3, height_ratios=[1.25, 1], hspace=0.48, wspace=0.55)
        ax_a = fig.add_subplot(grid[0, :])
        ax_b, ax_c, ax_d = (fig.add_subplot(grid[1, i]) for i in range(3))

        left = np.zeros(len(by_country))
        for sector in ["Steel", "Chemical", "Cement"]:
            values = by_country[sector].values
            ax_a.barh(by_country.index, values, left=left, height=0.72, color=SECTOR_COLORS[sector],
                      label=sector, edgecolor="white", linewidth=0.4)
            left += values
        for i, total in enumerate(by_country["Total"]):
            if total > 0:
                ax_a.text(total + 1, i, f"{total:,}", ha="left", va="center", fontsize=8)
        ax_a.set_xlim(0, by_country["Total"].max() * 1.13)
        ax_a.set_xlabel("Number of unique industrial plants")
        ax_a.set_title("A. Geographic distribution of industrial plants", loc="left", fontweight="bold")
        ax_a.legend(loc="lower right", frameon=False, ncol=3, fontsize=9)
        style_industry_axes(ax_a)

        horizontal_bar(ax_b, summary["steel"], SECTOR_COLORS["Steel"],
                       "B. Steel production technologies", "Number of plants")
        horizontal_bar(ax_c, summary["chemical"], SECTOR_COLORS["Chemical"],
                       "C. Chemical primary products", "Number of product occurrences")
        horizontal_bar(ax_d, summary["cement"], SECTOR_COLORS["Cement"],
                       "D. Cement plant types", "Number of plants")

        n = summary["n"]
        fig.suptitle("Industrial Plant Dataset: ASEAN Coverage and Composition",
                     fontsize=15, fontweight="bold", y=0.995)
        fig.text(0.5, 0.958,
                 f"Steel: {n['Steel']:,}  |  Chemical: {n['Chemical']:,}  |  "
                 f"Cement: {n['Cement']:,}  |  Total: {sum(n.values()):,} unique plants",
                 ha="center", fontsize=10, color="#555555")
        fig.subplots_adjust(top=0.89, bottom=0.13, left=0.16, right=0.97)
        save_figure(fig, filename, dpi=600, facecolor="white")
