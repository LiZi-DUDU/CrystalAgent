#!/usr/bin/env python3
"""Draw manuscript Figure 4 in PNG, SVG and PDF formats.

Panels a-b compare the frozen router, fixed single model and frozen ensemble
on identical complete-case subsets. Panel c reports stratified route stability.
Panel d reports pooled paired-bootstrap MAE differences matching Table S6a.
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.legend_handler import HandlerBase
import numpy as np


CRYSTAL_SYSTEMS = [
    "Triclinic", "Trigonal", "Hexagonal", "Monoclinic",
    "Tetragonal", "Orthorhombic", "Cubic",
]

def one_decimal_half_up(value):
    """Format percentages using conventional half-up rounding."""
    return format(
        Decimal(str(value)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP),
        "f",
    )


def signed_four_decimals(value):
    """Use a typographic minus sign for compact in-panel statistics."""
    return f"{value:+.4f}".replace("-", "−")


WIDTH_MM = 183.0
HEIGHT_MM = 120.0
DPI = 600

C_ROUTER = "#2c7bb6"
C_FIXED = "#d95f5f"
C_ENSEMBLE = "#fdae61"
C_GAIN = "#238b45"
C_NEUTRAL = "#666666"
C_BG = "#fdae61"
C_CI_RED = "#f4c7c7"
C_CI_ORANGE = "#fde0bd"


class SplitCIHandle:
    """Legend token for the two CI-band colors used in panel d."""


class HandlerSplitCI(HandlerBase):
    def create_artists(self, legend, orig_handle, xdescent, ydescent,
                       width, height, fontsize, trans):
        half = width / 2.0
        return [
            Rectangle((xdescent, ydescent), half, height,
                      facecolor=C_CI_RED, edgecolor="none", transform=trans),
            Rectangle((xdescent + half, ydescent), half, height,
                      facecolor=C_CI_ORANGE, edgecolor="none", transform=trans),
            Rectangle((xdescent, ydescent), width, height,
                      facecolor="none", edgecolor="#aaaaaa", linewidth=0.5,
                      transform=trans),
        ]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": 6.2,
    "axes.titlesize": 7.5,
    "axes.labelsize": 6.5,
    "xtick.labelsize": 5.2,
    "ytick.labelsize": 5.5,
    "legend.fontsize": 5.6,
    "figure.dpi": DPI,
    "savefig.dpi": DPI,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
})


def improvement_label(router, fixed):
    reduction = (fixed - router) / fixed * 100.0
    if abs(reduction) < 0.05:
        return "0%", C_NEUTRAL
    if reduction > 0:
        return f"−{reduction:.1f}%", C_GAIN
    return f"+{abs(reduction):.1f}%", "#b2182b"


def draw_strategy_panel(ax, rows, overall, letter, title, ylabel):
    x = np.arange(len(rows), dtype=float)
    width = 0.245
    router = np.asarray([row["router"] for row in rows])
    fixed = np.asarray([row["fixed"] for row in rows])
    ensemble = np.asarray([row["ensemble"] for row in rows])

    ax.bar(x - width, router, width, color=C_ROUTER, edgecolor="white",
           linewidth=0.25, label="CrystalAgent", zorder=3)
    ax.bar(x, fixed, width, color=C_FIXED, edgecolor="white",
           linewidth=0.25, label="Fixed single model", zorder=3)
    ax.bar(x + width, ensemble, width, color=C_ENSEMBLE, edgecolor="white",
           linewidth=0.25, label="Frozen ensemble", zorder=3)

    data_max = float(max(router.max(), fixed.max(), ensemble.max()))
    step = data_max * 0.035
    annotation_tops = []
    for i, row in enumerate(rows):
        group_top = max(row["router"], row["fixed"], row["ensemble"])
        gain, color = improvement_label(row["router"], row["fixed"])
        ax.text(x[i], group_top + step,
                f"{row['route_model']}\n{gain}",
                ha="center", va="bottom", fontsize=5.0,
                color=color, linespacing=1.0)
        annotation_tops.append(group_top + 3.1 * step)

    ax.set_ylim(0, max(annotation_tops) * 1.06)
    ax.set_xticks(x)
    ax.set_xticklabels([row["display"] for row in rows], rotation=30,
                       ha="right", rotation_mode="anchor")
    ax.set_ylabel(ylabel)
    ax.set_title(f"({letter}) {title}", loc="left", fontweight="bold", pad=3)
    ax.grid(axis="y", color="#dddddd", linewidth=0.4, alpha=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.margins(x=0.025)
    ax.text(0.985, 0.985,
            f"n = {overall['n']:,}; fixed: {overall['baseline']}",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=5.0, color="#555555")


def draw_route_stability(ax, stability):
    x = np.arange(len(CRYSTAL_SYSTEMS))
    width = 0.24
    fe = [
        stability["formation_energy"]["agreement_rate"][system.lower()] * 100
        for system in CRYSTAL_SYSTEMS
    ]
    bg = [
        stability["band_gap"]["agreement_rate"][system.lower()] * 100
        for system in CRYSTAL_SYSTEMS
    ]

    bars_fe = ax.bar(x - width / 2, fe, width, color=C_ROUTER,
                     edgecolor="white", linewidth=0.25,
                     label="Formation energy", zorder=3)
    bars_bg = ax.bar(x + width / 2, bg, width, color=C_BG,
                     edgecolor="white", linewidth=0.25,
                     label="Band gap", zorder=3)
    ax.axhline(100, color="#777777", linewidth=0.7, linestyle=":", zorder=2)

    for bars, values in ((bars_fe, fe), (bars_bg, bg)):
        for bar, value in zip(bars, values):
            label = "100" if value >= 99.95 else one_decimal_half_up(value)
            ax.text(bar.get_x() + bar.get_width() / 2, value - 1.4,
                    label, ha="center", va="top", fontsize=5.0,
                    color="white", fontweight="bold")

    ax.set_title("(c) Route stability", loc="left", fontweight="bold", pad=3)
    ax.set_ylabel("Route agreement (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(CRYSTAL_SYSTEMS, rotation=30, ha="right",
                       rotation_mode="anchor")
    ax.set_ylim(0, 104)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", color="#dddddd", linewidth=0.4, alpha=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), borderaxespad=0, frameon=False, ncol=2,
              handlelength=1.2, handletextpad=0.4)
    ax.margins(x=0.065)


def row_limits(distributions):
    values = np.concatenate([np.asarray(d) for d in distributions] +
                            [np.asarray([0.0])])
    lo, hi = float(values.min()), float(values.max())
    span = max(hi - lo, 1e-6)
    return lo - 0.08 * span, hi + 0.08 * span


def draw_bootstrap_grid(fig, subspec, pooled_dist, pooled_summary):
    inner = subspec.subgridspec(
        2, 4,
        height_ratios=(0.27, 1.0),
        wspace=0.34,
        hspace=0.36,
    )
    header = fig.add_subplot(inner[0, :])
    header.axis("off")
    header.text(0.0, 0.5, "(d) Bootstrap MAE differences",
                ha="left", va="center", fontsize=7.5, fontweight="bold")

    axes = [fig.add_subplot(inner[1, i]) for i in range(4)]
    plot_order = (
        ("formation_energy", "single"),
        ("formation_energy", "ensemble"),
        ("band_gap", "single"),
        ("band_gap", "ensemble"),
    )
    colors = {"single": "#d7191c", "ensemble": C_ENSEMBLE}
    titles = {
        ("formation_energy", "single"): "CrystalAgent − SevenNet",
        ("formation_energy", "ensemble"): "CrystalAgent − ensemble",
        ("band_gap", "single"): "CrystalAgent − CHGNet",
        ("band_gap", "ensemble"): "CrystalAgent − ensemble",
    }
    units = {"formation_energy": "eV/atom", "band_gap": "eV"}
    limits = {
        task: row_limits([pooled_dist[task][key]
                          for key in ("single", "ensemble")])
        for task in ("formation_energy", "band_gap")
    }

    for index, (task, comparator) in enumerate(plot_order):
        ax = axes[index]
        distribution = pooled_dist[task][comparator]
        summary = pooled_summary["tasks"][task]["comparisons"][comparator]
        color = colors[comparator]

        ax.hist(distribution, bins=55, density=True, color=color,
                alpha=0.62, edgecolor="none", zorder=2)
        density_top = ax.get_ylim()[1]
        ax.set_ylim(0, density_top / 0.66)
        lo, hi = summary["ci"]
        ci_color = C_CI_RED if comparator == "single" else C_CI_ORANGE
        ax.axvspan(lo, hi, ymin=0, ymax=0.70,
                   facecolor=ci_color, edgecolor="#aaaaaa",
                   linewidth=0.45, zorder=1)
        ax.axvline(0, color="#555555", linewidth=0.75,
                   linestyle="--", ymin=0, ymax=0.70, zorder=4)
        ax.axvline(summary["observed_difference"], color="black",
                   linewidth=0.8, ymin=0, ymax=0.70, zorder=5)
        ax.set_xlim(*limits[task])
        ax.set_title(titles[(task, comparator)], fontsize=5.5,
                     fontweight="bold", pad=2)
        ax.set_xlabel(f"MAE difference ({units[task]})", fontsize=5.2)
        ax.set_yticks([])
        if index in (0, 2):
            row_name = "Formation energy" if task == "formation_energy" else "Band gap"
            ax.set_ylabel(row_name, fontsize=5.8)

        observed = summary["observed_difference"]
        annotation = (
            f"n={pooled_summary['tasks'][task]['n']:,}; "
            f"ΔMAE={signed_four_decimals(observed)}\n"
            f"95% CI [{signed_four_decimals(lo)}, "
            f"{signed_four_decimals(hi)}]"
        )
        ax.text(0.5, 0.96, annotation, transform=ax.transAxes,
                ha="center", va="top", fontsize=5.0,
                linespacing=1.12, color="#222222")

    handles = [
        Line2D([0], [0], color="black", linewidth=0.8,
               label="Observed difference"),
        Line2D([0], [0], color="#555555", linewidth=0.75,
               linestyle="--", label="Zero"),
        SplitCIHandle(),
    ]
    labels = ["Observed difference", "Zero", "95% bootstrap CI"]
    header.legend(handles=handles, labels=labels, loc="center right", ncol=3,
                  frameon=False, fontsize=5.0, handlelength=1.4,
                  columnspacing=0.9,
                  handler_map={SplitCIHandle: HandlerSplitCI()})


def render(out, rows, stability, pooled_dist, pooled_summary):
    def panels(task):
        subset = {row["system"]: row for row in rows if row["task"] == task}
        return [dict(subset[s.lower()], display=s) for s in CRYSTAL_SYSTEMS], subset["overall"]

    fe_rows, fe_overall = panels("formation_energy")
    bg_rows, bg_overall = panels("band_gap")


    fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4))
    outer = fig.add_gridspec(
        3, 2,
        left=0.065, right=0.992, bottom=0.085, top=0.905,
        wspace=0.22, hspace=0.67,
        height_ratios=(1.0, 0.68, 0.82),
    )
    ax_a = fig.add_subplot(outer[0, 0])
    ax_b = fig.add_subplot(outer[0, 1])
    ax_c = fig.add_subplot(outer[1, :])

    draw_strategy_panel(ax_a, fe_rows, fe_overall, "a",
                        "Formation energy", "MAE (eV/atom)")
    draw_strategy_panel(ax_b, bg_rows, bg_overall, "b",
                        "Band gap", "MAE (eV)")
    draw_route_stability(ax_c, stability)
    draw_bootstrap_grid(fig, outer[2, :], pooled_dist, pooled_summary)

    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.992), handlelength=1.4,
               columnspacing=1.8)

    output_stem = out / "figure4"
    common = dict(facecolor="white", edgecolor="none")
    fig.savefig(str(output_stem) + ".png", dpi=DPI, **common)
    fig.savefig(str(output_stem) + ".svg", **common)
    fig.savefig(str(output_stem) + ".pdf", **common)
    plt.close(fig)
