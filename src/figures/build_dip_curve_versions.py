#!/usr/bin/env python3
"""Add Lee/Bonev experimental and theoretical Dip curves to three figure designs.

Existing figures are preserved. The four-panel r_c/q design moves its lower
legends above the panels and adds Dip panels e/f. The two 95% CI radius-method
layouts omit their bottom notes and add Dip curve panels. A standalone two-panel
Dip figure is also produced. All curves come from the validated cached fits.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from plot_style import PALETTE, add_organism_icon, panel_title
import build_radius_method_comparison as base
import build_radius_method_comparison_ci95 as ci95
import plot_combined_rc_q as main_base

base.plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
DIP_KEYS = ["lee2023_mnpc_pooled", "bonev2017_mesc_mean"]
DIP_TITLES = {
    "lee2023_mnpc_pooled": "Lee et al. 2023, mNPC",
    "bonev2017_mesc_mean": "Bonev et al. 2017, mESC",
}
DIP_PANEL_TAGS = {"lee2023_mnpc_pooled": "b", "bonev2017_mesc_mean": "c"}


def load_dip_curves():
    parameters = pd.read_csv(HERE / "dip_lee2023_bonev2017_parameters.csv").set_index("key")
    curves = pd.read_csv(HERE / "dip_lee2023_bonev2017_curves.csv")
    result = {}
    for key in DIP_KEYS:
        group = curves[curves.key.eq(key)].sort_values("s_kb").reset_index(drop=True)
        assert len(group) > 20 and group.s_kb.is_monotonic_increasing
        assert np.isfinite(group.dip_theory_log_derivative).all()
        assert np.isfinite(group.experimental_log_derivative).any()
        assert key in parameters.index
        result[key] = {"parameters": parameters.loc[key], "curves": group}
    return result


def save_figure(fig, stem: str, dpi: int = 400):
    paths = {}
    for extension in ("png", "pdf", "svg"):
        path = HERE / f"{stem}.{extension}"
        fig.savefig(path, dpi=dpi if extension == "png" else None,
                    bbox_inches="tight", pad_inches=0.04)
        assert path.is_file() and path.stat().st_size > 0
        paths[extension] = path
    base.plt.close(fig)
    return paths


def draw_dip_panel(ax, dip_data, key: str, panel_tag: str | None = None,
                   show_legend: bool = False, centered_panel_tag: bool = False):
    """Draw experiment and fitted theory on the established 5–100-kb view."""
    frame = dip_data[key]["curves"]
    s = frame.s_kb.to_numpy(dtype=float)
    experiment = frame.experimental_log_derivative.to_numpy(dtype=float)
    theory = frame.dip_theory_log_derivative.to_numpy(dtype=float)
    visible = (s >= 5) & (s <= 100)
    exp_valid = visible & np.isfinite(experiment)
    theory_valid = visible & np.isfinite(theory)
    ax.plot(s[exp_valid], experiment[exp_valid], color=PALETTE["p_of_s"], lw=1.35,
            label="Experiment", zorder=3)
    ax.plot(s[theory_valid], theory[theory_valid], color=PALETTE["dip"], lw=1.35, ls="--",
            label="Looped-polymer theory", zorder=2)
    ax.set_xlim(5, 100)
    ax.set_ylim(-1.5, -0.2)
    ax.set_xticks([20, 40, 60, 80, 100])
    ax.set_yticks(np.arange(-1.4, -0.19, 0.2))
    ax.set_xlabel("Genomic separation $s$ (kb)")
    ax.set_ylabel("log-derivative of $P(s)$")
    if panel_tag:
        panel_title(ax, panel_tag, DIP_TITLES[key])
    else:
        ax.set_title(DIP_TITLES[key], fontweight="normal", pad=5)
    base.clean_axis(ax, grid=None)
    if show_legend:
        ax.legend(loc="upper right", frameon=False, fontsize=8.5,
                  handlelength=2.2, borderaxespad=0.2)


def add_main_legends(fig):
    """Move the two original lower legends to the top of the expanded figure."""
    plt = base.plt
    protocol_handles = [
        Line2D([], [], color=main_base.COLORS[key], marker="o", ms=4.2, lw=0,
               mfc="white", mec=main_base.COLORS[key], mew=1.0,
               label=main_base.PROTOCOL_LABELS[key]) for key in main_base.PROTOCOL_KEYS
    ] + [
        Line2D([], [], color=main_base.DROS_SOURCE_COLORS["Ulyanov"], marker="o",
               ms=4.2, lw=0, mfc="white", mec=main_base.DROS_SOURCE_COLORS["Ulyanov"],
               mew=1.0, label="Ulyanov et al. 2021, scHi-C")
    ]
    study_handles = [
        Line2D([], [], color=main_base.STUDY_COLORS[study], marker="o", ms=4.2, lw=0,
               mfc="white", mec=main_base.STUDY_COLORS[study], mew=1.0,
               label=main_base.STUDY_LABELS[study])
        for study in main_base.STUDY_MARKERS
    ] + [
        Line2D([], [], color=main_base.DROS_SOURCE_COLORS["Mateo"], marker="o",
               ms=4.2, lw=0, mfc="white", mec=main_base.DROS_SOURCE_COLORS["Mateo"],
               mew=1.0, label="Mateo et al. 2019, FISH")
    ]
    fish_handles = [
        study_handles[0], study_handles[3], study_handles[1],
        study_handles[4], study_handles[2], study_handles[5],
    ]
    fig.legend(handles=fish_handles, loc="upper left", ncol=3, frameon=False,
               bbox_to_anchor=(0.045, 0.997), handlelength=1.0, columnspacing=1.0,
               handletextpad=0.4, labelspacing=0.5, fontsize=6.1)
    fig.legend(handles=protocol_handles, loc="upper right", ncol=2, frameon=False,
               bbox_to_anchor=(0.995, 0.997), handlelength=1.0, columnspacing=1.0,
               handletextpad=0.4, labelspacing=0.5, fontsize=6.1)


def draw_main_rc_q_panels(fig, grid):
    """Draw original panels a–d without any elements below their x labels."""
    plt = base.plt
    table = pd.read_csv(HERE / "rc_q_estimates.csv")
    dros = table[table.analysis_group.eq("Drosophila") &
                 table.fish_group.isin(["rep1", "rep2", "merged"])].copy()
    assert len(dros) == 3 and dros.estimate_available.all()

    mesc = table[table.analysis_group.eq("mESC")].copy()
    mesc["protocol_key"] = main_base.protocol_key(mesc)
    mesc = mesc[mesc.protocol_key.isin(main_base.PROTOCOL_KEYS)].copy()
    mesc["study"] = mesc.panel_id.map(main_base.study_name)
    mesc["series_order"] = mesc.panel_id.map(
        {key: i for i, key in enumerate(main_base.SERIES_ORDER)}
    )
    assert len(mesc) == 27 and set(mesc.resolution_kb) == {5, 25, 30}
    assert mesc.estimate_available.all()
    murphy = mesc[mesc.panel_id.eq("murphy")].copy()
    assert len(murphy) == 3

    axes = [fig.add_subplot(grid[0, index]) for index in range(4)]
    fly, mouse, radius, recovery = axes

    for _, row in dros.iterrows():
        group = row.fish_group
        xerr = np.array([[max(0.0, row.rc_nm - row.rc_ci_low_nm)],
                         [max(0.0, row.rc_ci_high_nm - row.rc_nm)]])
        yerr = np.array([[max(0.0, row.q - row.q_ci_low)],
                         [max(0.0, row.q_ci_high - row.q)]])
        fly.errorbar(row.rc_nm, row.q, xerr=xerr, yerr=yerr, fmt="o", ms=5.0,
                     mfc="white", mec=main_base.DROS_COLORS[group], mew=1.0,
                     ecolor=main_base.DROS_COLORS[group], elinewidth=0.8,
                     capsize=2, capthick=0.7, zorder=3)
        label_x, label_y, alignment = main_base.DROS_LABEL_POSITIONS[group]
        fly.annotate(main_base.DROS_LABELS[group], (row.rc_nm, row.q),
                     xytext=(label_x, label_y), textcoords="data", fontsize=7,
                     color=main_base.DROS_ANNOTATION_COLORS[group],
                     ha=alignment, va="center", zorder=5)
    fly.set(xlim=(100, 320), ylim=(0, 0.45),
            xlabel=r"Capture radius $r_c$ (nm)", ylabel=r"Contact recovery $p_c$")
    fly.set_xticks([100, 150, 200, 250, 300])
    fly.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    panel_title(fly, "a", "Drosophila replicates")

    for key in main_base.PROTOCOL_KEYS:
        row = murphy[murphy.protocol_key.eq(key)].iloc[0]
        color = main_base.COLORS[key]
        xerr = np.array([[max(0.0, row.rc_nm - row.rc_ci_low_nm)],
                         [max(0.0, row.rc_ci_high_nm - row.rc_nm)]])
        yerr = np.array([[max(0.0, row.q - row.q_ci_low)],
                         [max(0.0, row.q_ci_high - row.q)]])
        mouse.errorbar(row.rc_nm, row.q, xerr=xerr, yerr=yerr, fmt="o", ms=5.2,
                       mfc="white", mec=color, mew=1.0, ecolor=color,
                       elinewidth=0.8, capsize=2, capthick=0.7, zorder=3)
    mouse.set(xlim=(45, 160), ylim=(0, 0.40),
              xlabel=r"Capture radius $r_c$ (nm)", ylabel=r"Contact recovery $p_c$")
    mouse.set_xticks([50, 75, 100, 125, 150])
    mouse.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    panel_title(mouse, "b", "Mouse Hi-C protocols")

    bin_mesc = mesc[~mesc.protocol_key.eq("Nagano_scHi-C|all")]
    bin_offsets = {"scNanoHi-C|direct_only": -0.7, "Lee_2023_ESC|all": 0.7}
    plotted = 0
    for panel, ax, value, low, high, ylabel, title in [
        ("c", radius, "rc_nm", "rc_ci_low_nm", "rc_ci_high_nm",
         r"Capture radius $r_c$ (nm)", "Capture radius vs bin size"),
        ("d", recovery, "q", "q_ci_low", "q_ci_high",
         r"Contact recovery $p_c$", "Contact recovery vs bin size"),
    ]:
        for bin_size in [5, 25, 30]:
            for key in main_base.PROTOCOL_KEYS[1:]:
                group = bin_mesc[bin_mesc.resolution_kb.eq(bin_size) &
                                 bin_mesc.protocol_key.eq(key)].sort_values("series_order")
                if group.empty:
                    continue
                within = (np.linspace(-0.28, 0.28, len(group)) if len(group) > 1
                          else np.array([0.0]))
                for offset, (_, row) in zip(within, group.iterrows()):
                    x = bin_size + bin_offsets[key] + offset
                    main_base.errorbar(ax, x, row[value], row[low], row[high],
                                       main_base.STUDY_MARKERS[row.study],
                                       main_base.COLORS[key],
                                       marker_color=main_base.STUDY_COLORS[row.study])
                    plotted += 1
        ax.set(xlim=(0.5, 33.2), xlabel="Bin size (kb)", ylabel=ylabel)
        ax.set_xticks([5, 10, 15, 20, 25, 30])
        lower, upper = bin_mesc[low].min(), bin_mesc[high].max()
        padding = 0.11 * (upper - lower)
        ax.set_ylim(max(0, lower - padding), upper + padding)
        panel_title(ax, panel, title)
    assert plotted == 36

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(False)
    return axes


def plot_expanded_main(dip_data):
    base.setup_style()
    fig = base.plt.figure(figsize=(10.2, 7.5))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.0],
                             left=0.06, right=0.995, top=0.84, bottom=0.075,
                             hspace=0.43)
    top = outer[0].subgridspec(1, 4, wspace=0.38)
    draw_main_rc_q_panels(fig, top)
    add_main_legends(fig)
    bottom = outer[1].subgridspec(1, 2, wspace=0.24)
    for index, key in enumerate(DIP_KEYS):
        ax = fig.add_subplot(bottom[0, index])
        draw_dip_panel(ax, dip_data, key, panel_tag=chr(101 + index),
                       show_legend=index == 0)
    return save_figure(fig, "fig_r_q_main_with_dip_curves", dpi=600)


def draw_radius_table_top(fig, grid, table):
    entries, n = base.row_layout(table)
    top = grid.subgridspec(1, 2, width_ratios=[1.85, 1.0], wspace=0.10)
    table_ax = fig.add_subplot(top[0, 0])
    plot_ax = fig.add_subplot(top[0, 1])
    table_ax.set_xlim(0, 1)
    table_ax.set_ylim(-1.6, n + 0.8)
    table_ax.axis("off")
    plot_ax.set_ylim(-1.6, n + 0.8)
    table_ax.text(0, n + 0.25, "Method / dataset", fontsize=8, fontweight="bold", va="bottom")
    table_ax.text(0.75, n + 0.25, "$r$ (nm)", fontsize=8, fontweight="bold", ha="right", va="bottom")
    table_ax.text(0.86, n + 0.25, "$q$", fontsize=8, fontweight="bold", ha="right", va="bottom")
    table_ax.text(0.98, n + 0.25, "$\\rho$", fontsize=8, fontweight="bold", ha="right", va="bottom")
    table_ax.plot([0, 1], [n, n], color=base.BLACK, lw=0.8, clip_on=False)
    for entry in entries:
        y = entry["y"]
        if entry["kind"] == "header":
            table_ax.text(0, y, entry["label"], fontsize=8.2, fontweight="bold", va="center")
            table_ax.plot([0, 1], [y - 0.58, y - 0.58], color="#D8D8D8", lw=0.55)
            continue
        row = table.loc[entry["index"]]
        color = base.METHOD_COLORS[row.method]
        table_ax.text(0.018, y, entry["label"], fontsize=7.25, va="center")
        table_ax.text(0.75, y, f"{row.radius_nm:.1f}", fontsize=7.4, ha="right", va="center")
        table_ax.text(0.86, y, "—" if pd.isna(row.q) else f"{row.q:.3f}",
                      fontsize=7.4, ha="right", va="center")
        table_ax.text(0.98, y, "—" if pd.isna(row.spearman_rho) else f"{row.spearman_rho:.3f}",
                      fontsize=7.4, ha="right", va="center")
        has_ci = ci95.interval_error(row) is not None
        plot_ax.errorbar(row.radius_nm, y, xerr=ci95.interval_error(row),
                         fmt="o", ms=4.6, color=color, ecolor=color, elinewidth=1.0,
                         capsize=2.5 if has_ci else 0, capthick=0.85,
                         markerfacecolor="white", markeredgecolor=color,
                         markeredgewidth=1.05, zorder=4)
    table_ax.plot([0, 1], [-0.6, -0.6], color=base.BLACK, lw=0.8, clip_on=False)
    upper, ticks = ci95.axis_spec(table)
    plot_ax.set(xlim=(0, upper), xlabel="Radius / FISH threshold (nm)")
    plot_ax.set_xticks(ticks)
    plot_ax.set_yticks([])
    base.clean_axis(plot_ax, grid=None)
    plot_ax.spines["left"].set_visible(False)
    plot_ax.tick_params(axis="y", length=0)


def draw_radius_forest_top(fig, grid, table):
    entries, n = base.row_layout(table)
    top = grid.subgridspec(1, 3, width_ratios=[1.10, 1.20, 1.10], wspace=0)
    ax = fig.add_subplot(top[0, 1])
    ax.set_box_aspect(1)
    ax.set_ylim(-1.7, n + 0.6)
    upper, ticks = ci95.axis_spec(table)
    ax.set_xlim(0, upper)
    method_headers = []
    for entry in entries:
        y = entry["y"]
        if entry["kind"] == "header":
            label = ax.text(-0.94, y, entry["label"], transform=ax.get_yaxis_transform(),
                            fontsize=11.2, fontweight="bold", ha="left", va="center",
                            clip_on=False)
            method_headers.append((label, entry["label"], y))
            ax.axhline(y - 0.58, color="#E2E2E2", lw=0.55, zorder=0)
            continue
        row = table.loc[entry["index"]]
        color = base.METHOD_COLORS[row.method]
        has_ci = ci95.interval_error(row) is not None
        ax.errorbar(row.radius_nm, y, xerr=ci95.interval_error(row),
                    fmt="o", ms=4.8, color=color, ecolor=color, elinewidth=1.05,
                    capsize=2.7 if has_ci else 0, capthick=0.9,
                    markerfacecolor="white", markeredgecolor=color,
                    markeredgewidth=1.05, zorder=4)
        ax.text(-0.92, y, entry["label"], transform=ax.get_yaxis_transform(),
                fontsize=10.25, ha="left", va="center", clip_on=False)
        value = (f"{row.radius_nm:.1f} [{row.ci_low_nm:.1f}, {row.ci_high_nm:.1f}]"
                 if has_ci else f"{row.radius_nm:.1f}; CI unavailable")
        ax.text(1.06, y, value, transform=ax.get_yaxis_transform(), fontsize=10.1,
                ha="left", va="center", clip_on=False)
    ax.text(1.06, method_headers[0][2], "$r$ [95% CI] (nm)",
            transform=ax.get_yaxis_transform(), fontsize=11, fontweight="bold",
            ha="left", va="center", clip_on=False)
    ax.axhline(-0.6, color=base.BLACK, lw=0.8)
    ax.set_yticks([])
    ax.set_xticks(ticks)
    ax.set_xlabel("Radius / FISH threshold (nm)")
    base.clean_axis(ax, grid=None)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    # Replace the detached method legend with a symbol after each heading.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for label, method, y in method_headers:
        bounds = label.get_window_extent(renderer=renderer)
        marker_offset = renderer.points_to_pixels(6.0)
        marker_x = ax.transAxes.inverted().transform(
            (bounds.x1 + marker_offset, bounds.y0)
        )[0]
        color = base.METHOD_COLORS[method]
        ax.plot([marker_x], [y], transform=ax.get_yaxis_transform(), lw=0,
                marker="o", ms=4.8, clip_on=False, markerfacecolor="white",
                markeredgecolor=color, markeredgewidth=1.05, zorder=4)


def plot_radius_composite(table, dip_data, kind: str):
    assert kind in {"table", "forest"}
    base.setup_style()
    base.plt.rcParams.update({"axes.unicode_minus": False, "svg.fonttype": "none",
                              "pdf.fonttype": 42})
    if kind == "forest":
        # All three plotting areas have identical square dimensions.
        fig = base.plt.figure(figsize=(8.2, 6.95))
        outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.0],
                                 left=0.04, right=0.96, top=0.92, bottom=0.06,
                                 hspace=0.36)
    else:
        fig = base.plt.figure(figsize=(9.2, 8.0))
        outer = fig.add_gridspec(2, 1, height_ratios=[1.55, 1.0],
                                 left=0.04, right=0.98, top=0.85, bottom=0.07,
                                 hspace=0.38)
    if kind == "table":
        draw_radius_table_top(fig, outer[0], table)
        title = "(a) Radius estimates from Pairs–triples, Dip, and Correlation"
        base.method_legend(fig)
        title_y = 0.985
    else:
        draw_radius_forest_top(fig, outer[0], table)
        add_organism_icon(fig.axes[-1], "mouse", xy=(0.97, 0.98), zoom=0.13)
        title = "(a)\nCapture-radius estimates"
        title_y = 0.985
    fig.suptitle(title, fontsize=11, fontweight="normal", y=title_y)
    if kind == "forest":
        bottom = outer[1].subgridspec(
            1, 5, width_ratios=[0.18, 1.2, 0.2, 1.2, 0.62], wspace=0
        )
        bottom_slots = [1, 3]
    else:
        bottom = outer[1].subgridspec(1, 2, wspace=0.24)
        bottom_slots = [0, 1]
    for index, key in enumerate(DIP_KEYS):
        ax = fig.add_subplot(bottom[0, bottom_slots[index]])
        if kind == "forest":
            ax.set_box_aspect(1)
        draw_dip_panel(ax, dip_data, key, panel_tag=chr(98 + index),
                       show_legend=index == 0, centered_panel_tag=kind == "forest")
        if kind == "forest":
            if index == 0:
                add_organism_icon(ax, "mouse", xy=(0.03, 0.96), zoom=0.14,
                                  box_alignment=(0.0, 1.0))
            else:
                add_organism_icon(ax, "mouse", zoom=0.14)
    stem = f"fig_radius_methods_{kind}_ci95_with_dip_curves"
    return save_figure(fig, stem)


def plot_standalone_dip(dip_data):
    base.setup_style()
    fig = base.plt.figure(figsize=(8.4, 3.9))
    grid = fig.add_gridspec(1, 2, left=0.075, right=0.99, top=0.75,
                            bottom=0.15, wspace=0.20)
    for index, key in enumerate(DIP_KEYS):
        ax = fig.add_subplot(grid[0, index])
        draw_dip_panel(ax, dip_data, key, panel_tag=chr(97 + index))
    handles = [
        Line2D([], [], color=PALETTE["p_of_s"], lw=1.5, label="Experiment"),
        Line2D([], [], color=PALETTE["dip"], lw=1.5, ls="--", label="Looped-polymer theory"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.89), handlelength=2.4, columnspacing=2.0)
    fig.suptitle("Dip fits: experiment versus looped-polymer theory",
                 fontsize=11, fontweight="normal", y=0.985)
    return save_figure(fig, "fig_dip_lee_bonev_two_panel")


def main():
    dip_data = load_dip_curves()
    radius_table = ci95.build_results(recompute_correlations=False)
    outputs = {
        "standalone": plot_standalone_dip(dip_data),
        "expanded_main": plot_expanded_main(dip_data),
        "radius_table": plot_radius_composite(radius_table, dip_data, "table"),
        "radius_forest": plot_radius_composite(radius_table, dip_data, "forest"),
    }
    for name, paths in outputs.items():
        print(name + ": " + ", ".join(str(path) for path in paths.values()))
    return outputs


if __name__ == "__main__":
    main()
