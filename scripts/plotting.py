"""Figure and table utilities shared by the analysis modules."""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.ticker import FuncFormatter

from scripts.common import FIGURES_DIR, RESULTS_DIR, iso2_to_name


def set_plot_style():
    sns.set_theme(style="whitegrid", context="paper")


def save_figure(fig, filename, dpi=300, **kwargs):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=dpi, bbox_inches="tight", **kwargs)
    plt.show()
    plt.close(fig)
    print(f"Saved figures/{filename}")


def save_table(df, filename, **kwargs):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / filename
    if path.suffix == ".csv":
        df.to_csv(path, **kwargs)
    else:
        df.to_parquet(path, **kwargs)
    print(f"Saved data/results/{filename}  {df.shape}")


def country_style(codes):
    """Country order, display names and colours shared by the per-country box plots."""
    order = sorted(set(codes))
    return dict(
        order=order,
        names={c: iso2_to_name(c) for c in order},
        palette=dict(zip(order, sns.color_palette("tab20", n_colors=len(order)))),
    )


def trim_upper(df, column, quantile):
    return df[df[column] <= df[column].quantile(quantile)]


def style_map_axes(ax, fontsize=8):
    ax.set_axis_on()
    ax.set_xlabel("Longitude", fontsize=fontsize)
    ax.set_ylabel("Latitude", fontsize=fontsize)
    ax.tick_params(axis="both", which="major", labelsize=fontsize)
    ax.grid(True, which="major", linestyle="--", linewidth=0.6, alpha=0.5)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(0.8)


def _pow10_label(value, _):
    if value == 0:
        return "0"
    if value < 0:
        return ""
    power = int(np.round(np.log10(value)))
    return rf"$10^{{{power}}}$" if np.isclose(value, 10 ** power) else ""


def set_symlog_pow10_xaxis(ax, xmax, linthresh=1.0):
    """Symmetric-log x-axis with ticks at 0 and integer powers of ten up to xmax."""
    ax.set_xscale("symlog", linthresh=linthresh)
    max_power = int(np.floor(np.log10(xmax))) if xmax > 0 else 0
    ax.set_xticks([0] + [10 ** p for p in range(max_power + 1)])
    ax.xaxis.set_major_formatter(FuncFormatter(_pow10_label))
