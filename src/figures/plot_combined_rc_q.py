"""Combined 2x2 fly/mouse r_c/p_c and bin-size figure.

Panel a (top-left) shows only the three native 10-kbp Drosophila replicate
estimates. Panel b (top-right) compares mouse protocols at 5 kbp. Panels c/d
(bottom row) show non-Nagano mESC estimates versus bin size. Error bars are
conditional 95% whole-cell bootstrap intervals; no cross-region or cross-study
averaging is used.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from build_rc_q_figures import setup_plotting
from plot_style import PALETTE, add_organism_icon, panel_title

HERE = Path(__file__).resolve().parent
STEM = "fig_r_q_main"

PROTOCOL_KEYS = ["Nagano_scHi-C|all", "scNanoHi-C|direct_only", "Lee_2023_ESC|all"]
COLORS = {
    "Nagano_scHi-C|all": PALETTE["pairs_triples"],
    "scNanoHi-C|direct_only": PALETTE["p_of_s"],
    "Lee_2023_ESC|all": PALETTE["correlation"],
}
ANNOTATION_COLORS = COLORS.copy()
PROTOCOL_LABELS = {
    "Nagano_scHi-C|all": "Nagano et al. 2017, scHi-C",
    "scNanoHi-C|direct_only": "Li et al. 2023, scNanoHi-C, direct only",
    "Lee_2023_ESC|all": "Lee et al. 2023, scHi-C",
}
DIRECT_LABELS = {
    "Nagano_scHi-C|all": "Nagano scHi-C",
    "scNanoHi-C|direct_only": "scNanoHi-C",
    "Lee_2023_ESC|all": "scHi-C",
}
SERIES_ORDER = [
    "hafner_chr3", "hafner_chr6", "takei_rep1", "takei_rep2", "takei_merged",
    "huang_129", "huang_CAST", "murphy", "jensen",
]
STUDY_MARKERS = {study: "o" for study in ["Hafner", "Takei", "Huang", "Murphy", "Jensen"]}
STUDY_COLORS = {
    "Hafner": PALETTE["pairs_triples"], "Takei": PALETTE["p_of_s"],
    "Huang": PALETTE["correlation"], "Murphy": PALETTE["dip"], "Jensen": "#636363",
}
STUDY_LABELS = {
    "Hafner": "Hafner et al. 2023, FISH",
    "Takei": "Takei et al. 2021, FISH",
    "Huang": "Huang et al. 2021, FISH",
    "Murphy": "Murphy et al. 2024, FISH",
    "Jensen": "Jensen et al. 2025, FISH",
}
DROS_COLORS = {group: PALETTE["dip"] for group in ["rep1", "rep2", "merged"]}
DROS_ANNOTATION_COLORS = DROS_COLORS.copy()
DROS_MARKERS = {group: "o" for group in DROS_COLORS}
DROS_LABELS = {
    "rep1": "rep1",
    "rep2": "rep2",
    "merged": "merged",
}
DROS_SOURCE_COLORS = {"Ulyanov": PALETTE["dip"], "Mateo": "#666666"}
DROS_LABEL_POSITIONS = {
    "rep1": (287, 0.275, "left"),
    "rep2": (192.6, 0.365, "center"),
    "merged": (200, 0.19, "center"),
}


def protocol_key(frame: pd.DataFrame) -> pd.Series:
    return frame.hic_protocol.astype(str) + "|" + frame.contact_class.astype(str)


def study_name(panel_id: str) -> str:
    return next(name for name in STUDY_MARKERS if panel_id.startswith(name.lower()))


def errorbar(ax, x, value, lower, upper, marker, color, size=3.8, marker_color=None):
    """Plot an original estimate with its asymmetric percentile interval."""
    error = np.array([[max(0.0, value - lower)], [max(0.0, upper - value)]])
    edge = color if marker_color is None else marker_color
    ax.errorbar(x, value, yerr=error, fmt="o", ms=size, mfc="white", mec=edge, mew=1.0,
                ecolor=color, elinewidth=0.75, capsize=1.8, capthick=0.7,
                alpha=1.0, zorder=3)


def main():
    table = pd.read_csv(HERE / "rc_q_estimates.csv")
    dros = table[table.analysis_group.eq("Drosophila") &
                 table.fish_group.isin(["rep1", "rep2", "merged"])].copy()
    assert len(dros) == 3 and dros.estimate_available.all()
    assert set(dros.fish_group) == set(DROS_MARKERS)

    mesc = table[table.analysis_group.eq("mESC")].copy()
    mesc["protocol_key"] = protocol_key(mesc)
    mesc = mesc[mesc.protocol_key.isin(PROTOCOL_KEYS)].copy()
    mesc["study"] = mesc.panel_id.map(study_name)
    mesc["series_order"] = mesc.panel_id.map({key: i for i, key in enumerate(SERIES_ORDER)})
    assert len(mesc) == 27 and set(mesc.resolution_kb) == {5, 25, 30}
    assert set(mesc.protocol_key) == set(PROTOCOL_KEYS)
    assert mesc.series_order.notna().all() and mesc.estimate_available.all()
    columns = ["rc_nm", "q", "rc_ci_low_nm", "rc_ci_high_nm", "q_ci_low", "q_ci_high"]
    assert np.isfinite(mesc[columns]).all().all()
    murphy = mesc[mesc.panel_id.eq("murphy")].copy()
    assert len(murphy) == 3 and murphy.estimate_available.all()

    plt = setup_plotting()
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.6), layout="constrained")
    # Keep only a narrow bottom strip for the two legend blocks.
    fig.get_layout_engine().set(rect=(0.0, 0.085, 1.0, 0.90))
    fly, mouse, radius, recovery = axes.ravel()

    # a: native 10-kbp Drosophila replicates only; all use circular markers.
    for _, row in dros.iterrows():
        group = row.fish_group
        xerr = np.array([[max(0.0, row.rc_nm - row.rc_ci_low_nm)],
                         [max(0.0, row.rc_ci_high_nm - row.rc_nm)]])
        yerr = np.array([[max(0.0, row.q - row.q_ci_low)],
                         [max(0.0, row.q_ci_high - row.q)]])
        fly.errorbar(row.rc_nm, row.q, xerr=xerr, yerr=yerr, fmt="o", ms=5.0,
                     mfc="white", mec=DROS_COLORS[group], mew=1.1, ecolor=DROS_COLORS[group],
                     elinewidth=0.8, capsize=2, capthick=0.7, zorder=3)
        label_x, label_y, horizontal_alignment = DROS_LABEL_POSITIONS[group]
        fly.annotate(DROS_LABELS[group], (row.rc_nm, row.q), xytext=(label_x, label_y),
                     textcoords="data", fontsize=9, color=DROS_ANNOTATION_COLORS[group],
                     ha=horizontal_alignment, va="center", zorder=5)
    fly.set_xlim(100, 320)
    fly.set_ylim(0, 0.45)
    fly.set_xticks([100, 150, 200, 250, 300])
    fly.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    fly.set_xlabel(r"Capture radius $r_c$ (nm)")
    fly.set_ylabel(r"Contact recovery $p_c$")
    panel_title(fly, "a", "Drosophila replicates (10 kb)")

    # b: current mouse protocol comparison, including Nagano.
    for key in PROTOCOL_KEYS:
        row = murphy[murphy.protocol_key.eq(key)].iloc[0]
        color = COLORS[key]
        xerr = np.array([[max(0.0, row.rc_nm - row.rc_ci_low_nm)],
                         [max(0.0, row.rc_ci_high_nm - row.rc_nm)]])
        yerr = np.array([[max(0.0, row.q - row.q_ci_low)],
                         [max(0.0, row.q_ci_high - row.q)]])
        mouse.errorbar(row.rc_nm, row.q, xerr=xerr, yerr=yerr, fmt="o", ms=5.2,
                       mfc="white", mec=color, mew=1.1, ecolor=color,
                       elinewidth=0.8, capsize=2, capthick=0.7, zorder=3)
    mouse.set_xlim(45, 160)
    mouse.set_ylim(0, 0.40)
    mouse.set_xticks([50, 75, 100, 125, 150])
    mouse.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    mouse.set_xlabel(r"Capture radius $r_c$ (nm)")
    mouse.set_ylabel(r"Contact recovery $p_c$")
    panel_title(mouse, "b", "Mouse Hi-C protocols (5 kb)")

    # c/d: previous bin-size panels; Nagano remains excluded.
    bin_mesc = mesc[~mesc.protocol_key.eq("Nagano_scHi-C|all")]
    bin_offsets = {"scNanoHi-C|direct_only": -0.7, "Lee_2023_ESC|all": 0.7}
    plotted = 0
    for panel, ax, value_column, low_column, high_column, ylabel, title in [
        ("c", radius, "rc_nm", "rc_ci_low_nm", "rc_ci_high_nm", r"Capture radius $r_c$ (nm)",
         "Capture radius vs bin size"),
        ("d", recovery, "q", "q_ci_low", "q_ci_high", r"Contact recovery $p_c$",
         "Contact recovery vs bin size"),
    ]:
        for bin_size in [5, 25, 30]:
            for key in PROTOCOL_KEYS[1:]:
                group = bin_mesc[bin_mesc.resolution_kb.eq(bin_size) & bin_mesc.protocol_key.eq(key) &
                                 bin_mesc.estimate_available].sort_values("series_order")
                if group.empty:
                    continue
                within = np.linspace(-0.28, 0.28, len(group)) if len(group) > 1 else np.array([0.0])
                for offset, (_, row) in zip(within, group.iterrows()):
                    x = bin_size + bin_offsets[key] + offset
                    y = row[value_column]
                    errorbar(ax, x, y, row[low_column], row[high_column],
                             STUDY_MARKERS[row.study], COLORS[key],
                             marker_color=STUDY_COLORS[row.study])
                    plotted += 1
        ax.set_xlim(0.5, 33.2)
        ax.set_xticks([5, 10, 15, 20, 25, 30])
        ax.set_xlabel("Bin size (kb)")
        ax.set_ylabel(ylabel)
        panel_title(ax, panel, title)
        lower = bin_mesc[low_column].min()
        upper = bin_mesc[high_column].max()
        padding = 0.11 * (upper - lower)
        ax.set_ylim(max(0, lower - padding), upper + padding)
    assert plotted == 36

    add_organism_icon(fly, "fly", zoom=0.16)
    add_organism_icon(mouse, "mouse", zoom=0.16)
    for ax in [radius, recovery]:
        add_organism_icon(ax, "mouse", xy=(0.43, 0.88), zoom=0.16,
                          box_alignment=(0.5, 0.5))

    for ax in axes.ravel():
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(False)

    protocol_handles = [
        plt.Line2D([], [], color=COLORS[key], marker="o", ms=4.5, lw=0,
                   mfc="white", mec=COLORS[key], mew=1.0,
                   label=PROTOCOL_LABELS[key]) for key in PROTOCOL_KEYS
    ] + [
        plt.Line2D([], [], color=DROS_SOURCE_COLORS["Ulyanov"], marker="o", ms=4.5, lw=0,
                   mfc="white", mec=DROS_SOURCE_COLORS["Ulyanov"], mew=1.0,
                   label="Ulyanov et al. 2021, scHi-C")
    ]
    study_handles = [
        plt.Line2D([], [], color=STUDY_COLORS[study], marker="o", ms=4.5, lw=0,
                   mfc="white", mec=STUDY_COLORS[study], mew=1.0,
                   label=STUDY_LABELS[study]) for study in STUDY_MARKERS
    ] + [
        plt.Line2D([], [], color=DROS_SOURCE_COLORS["Mateo"], marker="o", ms=4.5, lw=0,
                   mfc="white", mec=DROS_SOURCE_COLORS["Mateo"], mew=1.0,
                   label="Mateo et al. 2019, FISH")
    ]
    # Separate two-row legends: FISH at the lower left and Hi-C protocols at right.
    # Interleave the FISH handles because Matplotlib fills legend columns first.
    fish_legend_handles = [
        study_handles[0], study_handles[3],
        study_handles[1], study_handles[4],
        study_handles[2], study_handles[5],
    ]
    fig.legend(handles=fish_legend_handles, loc="lower left", ncol=3, frameon=False,
               bbox_to_anchor=(0.055, 0.005), handlelength=1.0, columnspacing=1.0,
               handletextpad=0.4, labelspacing=0.55, fontsize=8)
    fig.legend(handles=protocol_handles, loc="lower right", ncol=2, frameon=False,
               bbox_to_anchor=(0.995, 0.005), handlelength=1.0, columnspacing=1.0,
               handletextpad=0.4, labelspacing=0.55, fontsize=8)
    for extension in ["png", "pdf", "svg"]:
        fig.savefig(HERE / f"{STEM}.{extension}", dpi=600 if extension == "png" else None)
    plt.close(fig)
    print(f"Saved {STEM}: three Drosophila estimates in a; three mouse protocols in b; "
          "18 estimates in each of c/d.")


if __name__ == "__main__":
    main()
