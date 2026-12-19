"""Build publication Figure 3 with depth-matched protocol comparison in panel b.

Panels a, c, and d follow the supplied finalized reference layout. Panel b adds
exact common-depth inference (12 unique off-diagonal valid read pairs per cell,
10,000 bootstrap repetitions) as filled diamonds and solid intervals. Original
full-cohort estimates are open diamonds with dashed intervals and connectors.
Panel c includes the square-root relation r_c = 31.7 sqrt(s), s in kb.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REFERENCE_TABLE = HERE / "figure_3_reference_estimates.csv"
LATEST_TABLE = HERE / "rc_q_estimates_cell_cycle.csv"
DEPTH_TABLE = HERE / "fig3b_depth_matched_estimates.csv"
ASSETS = HERE / "assets"
FONT_PATH = ASSETS / "cmunrm.ttf"
OUTPUT_DIR = ROOT / "results" / "figures"
SOURCE_DIR = ROOT / "results" / "source_data"
G1_ID = "Murphy|pooled biological replicates|Murphy|Nagano_scHi-C|G1|all|MC1"

PROTOCOL_KEYS = ["Nagano_scHi-C|all", "scNanoHi-C|direct_only", "Lee_2023_ESC|all"]
COLORS = {
    "Nagano_scHi-C|all": "#0279EE",
    "scNanoHi-C|direct_only": "#FD9BED",
    "Lee_2023_ESC|all": "#75A025",
}
ANNOTATION_COLORS = {
    "Nagano_scHi-C|all": "#0279EE",
    "scNanoHi-C|direct_only": "#B34B96",
    "Lee_2023_ESC|all": "#55751B",
}
PROTOCOL_LABELS = {
    "Nagano_scHi-C|all": "Nagano et al. 2017, scHi-C (G1)",
    "scNanoHi-C|direct_only": "Li et al. 2023, scNanoHi-C, direct only",
    "Lee_2023_ESC|all": "Lee et al. 2023, scHi-C",
}
DIRECT_LABELS = {
    "Nagano_scHi-C|all": "Nagano scHi-C (G1)",
    "scNanoHi-C|direct_only": "scNanoHi-C",
    "Lee_2023_ESC|all": "scHi-C",
}
DATASET_BY_PROTOCOL = {
    "Nagano_scHi-C|all": "Nagano_2017_scHi-C_G1",
    "scNanoHi-C|direct_only": "Li_2023_scNanoHi-C_direct",
    "Lee_2023_ESC|all": "Lee_2023_scHi-C",
}
SERIES_ORDER = [
    "hafner_chr3", "hafner_chr6", "takei_rep1", "takei_rep2", "takei_merged",
    "huang_129", "huang_CAST", "murphy", "jensen",
]
STUDY_MARKERS = {"Hafner": "o", "Takei": "s", "Huang": "^", "Murphy": "D", "Jensen": "v"}
STUDY_LABELS = {
    "Hafner": "Hafner et al. 2023, FISH",
    "Takei": "Takei et al. 2021, FISH",
    "Huang": "Huang et al. 2021, FISH",
    "Murphy": "Murphy et al. 2024, FISH",
    "Jensen": "Jensen et al. 2025, FISH",
}
DROS_COLORS = {group: "#7A5195" for group in ["rep1", "rep2", "merged"]}
DROS_MARKERS = {group: "o" for group in DROS_COLORS}
DROS_LABEL_POSITIONS = {
    "rep1": (287, 0.275, "left"),
    "rep2": (192.6, 0.365, "center"),
    "merged": (200, 0.19, "center"),
}
VALUE_COLUMNS = ["rc_nm", "q", "rc_ci_low_nm", "rc_ci_high_nm", "q_ci_low", "q_ci_high"]


def setup_plotting():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager
    import matplotlib.pyplot as plt

    font_manager.fontManager.addfont(str(FONT_PATH))
    plt.rcParams.update({
        "font.family": "CMU Serif", "mathtext.fontset": "cm", "font.size": 19,
        "axes.labelsize": 22, "axes.titlesize": 23, "axes.titleweight": "normal",
        "axes.linewidth": 1.0, "axes.edgecolor": "#202020", "text.color": "#202020",
        "xtick.labelsize": 20, "ytick.labelsize": 20, "xtick.major.width": 1.0,
        "ytick.major.width": 1.0, "xtick.major.size": 4, "ytick.major.size": 4,
        "legend.fontsize": 18, "legend.frameon": False, "pdf.fonttype": 42,
        "ps.fonttype": 42, "svg.fonttype": "none", "savefig.bbox": "standard",
        "savefig.pad_inches": 0.0, "savefig.facecolor": "white", "figure.facecolor": "white",
    })
    return plt


def protocol_key(frame: pd.DataFrame) -> pd.Series:
    return frame.hic_protocol.astype(str) + "|" + frame.contact_class.astype(str)


def study_name(panel_id: str) -> str:
    return next(name for name in STUDY_MARKERS if panel_id.startswith(name.lower()))


def asymmetric_errors(row: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    xerr = np.array([[max(0.0, row.rc_nm - row.rc_ci_low_nm)],
                     [max(0.0, row.rc_ci_high_nm - row.rc_nm)]])
    yerr = np.array([[max(0.0, row.q - row.q_ci_low)],
                     [max(0.0, row.q_ci_high - row.q)]])
    return xerr, yerr


def add_icon(ax, plt, filename: str, position=(0.5, 0.965), zoom=0.28):
    from matplotlib.offsetbox import AnnotationBbox, OffsetImage

    path = ASSETS / filename
    artist = AnnotationBbox(
        OffsetImage(plt.imread(path), zoom=zoom), position,
        xycoords="axes fraction", frameon=False,
        box_alignment=(0.5, 1.0), pad=0,
    )
    ax.add_artist(artist)


def panel_heading(ax, label: str, title: str) -> None:
    ax.set_title(title, pad=23)
    ax.text(0.5, 1.135, f"({label})", transform=ax.transAxes,
            fontsize=27, fontweight="normal", ha="center", va="bottom")


def plot_errorbar(ax, row: pd.Series, x: float, y: float,
                  marker: str, color: str, size=7.0) -> None:
    lower = row.rc_ci_low_nm if y == row.rc_nm else row.q_ci_low
    upper = row.rc_ci_high_nm if y == row.rc_nm else row.q_ci_high
    error = np.array([[max(0.0, y - lower)], [max(0.0, upper - y)]])
    ax.errorbar(x, y, yerr=error, fmt=marker, ms=size, mfc=color, mec="white", mew=0.65,
                ecolor=color, elinewidth=1.0, capsize=2.8, capthick=0.9, alpha=0.90, zorder=3)


def load_inputs():
    reference = pd.read_csv(REFERENCE_TABLE)
    latest = pd.read_csv(LATEST_TABLE)
    dros = reference[reference.analysis_group.eq("Drosophila") &
                     reference.fish_group.isin(["rep1", "rep2", "merged"])].copy()
    assert len(dros) == 3 and dros.estimate_available.all()

    mesc = reference[reference.analysis_group.eq("mESC")].copy()
    mesc["protocol_key"] = protocol_key(mesc)
    mesc = mesc[mesc.protocol_key.isin(PROTOCOL_KEYS)].copy()
    mesc["study"] = mesc.panel_id.map(study_name)
    mesc["series_order"] = mesc.panel_id.map({key: i for i, key in enumerate(SERIES_ORDER)})
    assert len(mesc) == 27 and mesc.estimate_available.all()
    assert set(mesc.resolution_kb) == {5, 25, 30}

    original_b = mesc[mesc.panel_id.eq("murphy") &
                      ~mesc.protocol_key.eq("Nagano_scHi-C|all")].copy()
    g1 = latest[latest.comparison_id.eq(G1_ID)].copy()
    assert len(g1) == 1 and g1.estimate_available.all()
    g1["protocol_key"] = "Nagano_scHi-C|all"
    g1["study"] = "Murphy"
    g1["series_order"] = SERIES_ORDER.index("murphy")
    original_b = pd.concat([original_b, g1], ignore_index=True)
    assert len(original_b) == 3 and set(original_b.protocol_key) == set(PROTOCOL_KEYS)
    assert original_b.loc[original_b.protocol_key.eq("Nagano_scHi-C|all"), "cell_cycle"].eq("G1").all()
    assert np.isfinite(original_b[VALUE_COLUMNS]).all().all()

    depth = pd.read_csv(DEPTH_TABLE)
    assert len(depth) == 3 and depth.success.all()
    assert set(depth.dataset) == set(DATASET_BY_PROTOCOL.values())
    assert depth.depth.nunique() == 1 and depth.n_bootstrap.nunique() == 1
    depth_columns = ["r_c_nm", "p_c", "r_c_ci95_lo", "r_c_ci95_hi", "p_c_ci95_lo", "p_c_ci95_hi"]
    assert np.isfinite(depth[depth_columns]).all().all()
    assert (depth.bootstrap_acceptance > 0).all() and (depth.bootstrap_acceptance <= 1).all()
    return dros, mesc, original_b, depth


def draw_original_errorbar(ax, row: pd.Series, color: str) -> None:
    xerr, yerr = asymmetric_errors(row)
    artists = ax.errorbar(
        row.rc_nm, row.q, xerr=xerr, yerr=yerr, fmt="D", ms=7.0,
        mfc="white", mec=color, mew=1.2, ecolor=color,
        elinewidth=1.1, capsize=3.0, capthick=1.0, alpha=0.82, zorder=2,
    )
    for error_line in artists[1] + artists[2]:
        error_line.set_linestyle((0, (3, 2)))


def draw_matched_errorbar(ax, row: pd.Series, color: str) -> None:
    xerr = np.array([[max(0.0, row.r_c_nm - row.r_c_ci95_lo)],
                     [max(0.0, row.r_c_ci95_hi - row.r_c_nm)]])
    yerr = np.array([[max(0.0, row.p_c - row.p_c_ci95_lo)],
                     [max(0.0, row.p_c_ci95_hi - row.p_c)]])
    ax.errorbar(row.r_c_nm, row.p_c, xerr=xerr, yerr=yerr, fmt="D", ms=7.6,
                mfc=color, mec="white", mew=0.7, ecolor=color,
                elinewidth=1.2, capsize=3.0, capthick=1.0, zorder=3)


def draw_panel_b(ax, plt, original_b: pd.DataFrame, matched: pd.DataFrame):
    matched_by_dataset = matched.set_index("dataset")
    original_by_protocol = original_b.set_index("protocol_key")
    for key in PROTOCOL_KEYS:
        color = base_color = COLORS[key]
        original = original_by_protocol.loc[key]
        estimate = matched_by_dataset.loc[DATASET_BY_PROTOCOL[key]]
        ax.plot([original.rc_nm, estimate.r_c_nm], [original.q, estimate.p_c],
                color=base_color, lw=1.1, ls=(0, (3, 2)), alpha=0.65, zorder=1)
        draw_original_errorbar(ax, original, color)

    label_positions = {
        "Nagano_scHi-C|all": (0.64, 0.26),
        "scNanoHi-C|direct_only": (0.60, 0.43),
        "Lee_2023_ESC|all": (0.48, 0.65),
    }
    labels = []
    for key in PROTOCOL_KEYS:
        color = COLORS[key]
        estimate = matched_by_dataset.loc[DATASET_BY_PROTOCOL[key]]
        draw_matched_errorbar(ax, estimate, color)
        label = ax.annotate(
            DIRECT_LABELS[key], (estimate.r_c_nm, estimate.p_c), xytext=label_positions[key],
            textcoords="axes fraction", fontsize=18, color=ANNOTATION_COLORS[key],
            ha="center", va="center", zorder=5, annotation_clip=False,
            arrowprops=dict(arrowstyle="-", color=color, lw=0.8, alpha=0.55,
                            shrinkA=3, shrinkB=5),
        )
        labels.append(label)

    depth = int(matched.depth.iloc[0])
    original_lower = min(original_b.rc_ci_low_nm.min(), matched.r_c_ci95_lo.min())
    original_upper = max(original_b.rc_ci_high_nm.max(), matched.r_c_ci95_hi.max())
    xpad = 0.035 * max(1.0, original_upper - original_lower)
    ax.set_xlim(max(0.0, original_lower - xpad), original_upper + xpad)
    upper_y = max(0.40, float(original_b.q_ci_high.max()), float(matched.p_c_ci95_hi.max()))
    ax.set_ylim(0, min(1.02, upper_y * 1.10))
    x_low, x_high = ax.get_xlim()
    ax.set_xticks(np.arange(np.ceil(x_low / 50.0) * 50.0, x_high, 50.0))
    ax.set_yticks(np.arange(0.0, ax.get_ylim()[1], 0.1))
    ax.set_xlabel(r"Capture radius $r_c$ (nm)")
    ax.set_ylabel(r"Contact recovery $p_c$")
    panel_heading(ax, "b", "Protocol comparison | 5 kbp")
    add_icon(ax, plt, "mouse_twemoji.png", position=(0.12, 0.965), zoom=0.24)
    handles = [
        plt.Line2D([], [], color="#555555", marker="D", ms=6.5, lw=1.1,
                   mfc="#555555", mec="white", mew=0.6,
                   label=f"Matched depth ({depth} pairs/cell)"),
        plt.Line2D([], [], color="#555555", marker="D", ms=6.5, lw=1.0,
                   ls=(0, (3, 2)), mfc="white", mec="#555555", mew=1.0,
                   label="Original depth"),
    ]
    ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=14,
              handlelength=1.7, handletextpad=0.5, labelspacing=0.3, borderaxespad=0.5)
    return labels


def export_source_data(dros, bin_mesc, original_b, matched):
    data_columns = [
        "comparison_id", "analysis_group", "panel_id", "fish_group", "resolution_kb",
        "hic_protocol", "cell_cycle", "contact_class", "rc_nm", "q",
        "rc_ci_low_nm", "rc_ci_high_nm", "q_ci_low", "q_ci_high",
    ]
    extra_columns = ["depth_status", "reads_per_cell", "n_cells", "n_bootstrap", "bootstrap_acceptance"]
    exported = []
    for panel, frame in [("a", dros), ("c_d", bin_mesc)]:
        current = frame.copy()
        current.insert(0, "figure_panel", panel)
        for column in [*data_columns, *extra_columns]:
            if column not in current:
                current[column] = pd.NA
        current["depth_status"] = "original"
        current["n_bootstrap"] = current.get("n_bootstrap", pd.Series(1000, index=current.index))
        exported.append(current[["figure_panel", *data_columns, *extra_columns]])

    matched_by_dataset = matched.set_index("dataset")
    panel_b_rows = []
    for key in PROTOCOL_KEYS:
        original = original_b[original_b.protocol_key.eq(key)].iloc[0].copy()
        dataset = DATASET_BY_PROTOCOL[key]
        estimate = matched_by_dataset.loc[dataset]
        original["depth_status"] = "original"
        original["reads_per_cell"] = estimate.native_median_depth
        original["n_bootstrap"] = 1000
        original["bootstrap_acceptance"] = original.get("unique_valid_fraction", pd.NA)
        panel_b_rows.append(original)

        normalized = original.copy()
        normalized["comparison_id"] = f"{original.comparison_id}|downsampled_{int(estimate.depth)}_pairs_per_cell"
        normalized["rc_nm"] = estimate.r_c_nm
        normalized["q"] = estimate.p_c
        normalized["rc_ci_low_nm"] = estimate.r_c_ci95_lo
        normalized["rc_ci_high_nm"] = estimate.r_c_ci95_hi
        normalized["q_ci_low"] = estimate.p_c_ci95_lo
        normalized["q_ci_high"] = estimate.p_c_ci95_hi
        normalized["depth_status"] = "downsampled"
        normalized["reads_per_cell"] = int(estimate.depth)
        normalized["n_cells"] = int(estimate.n_cells)
        normalized["n_bootstrap"] = int(estimate.n_bootstrap)
        normalized["bootstrap_acceptance"] = estimate.bootstrap_acceptance
        panel_b_rows.append(normalized)

    panel_b = pd.DataFrame(panel_b_rows)
    panel_b.insert(0, "figure_panel", "b")
    for column in [*data_columns, *extra_columns]:
        if column not in panel_b:
            panel_b[column] = pd.NA
    exported.append(panel_b[["figure_panel", *data_columns, *extra_columns]])
    result = pd.concat(exported, ignore_index=True)
    for directory in [HERE, SOURCE_DIR]:
        result.to_csv(directory / "fig3_source_data.csv", index=False)
        panel_b[["figure_panel", *data_columns, *extra_columns]].to_csv(
            directory / "fig3b_source_data.csv", index=False
        )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    dros, mesc, original_b, matched = load_inputs()
    bin_mesc = mesc[~mesc.protocol_key.eq("Nagano_scHi-C|all") & ~mesc.panel_id.eq("jensen")].copy()
    assert len(bin_mesc) == 16 and bin_mesc.estimate_available.all()
    assert np.isfinite(bin_mesc[VALUE_COLUMNS]).all().all()

    plt = setup_plotting()
    fig_width, fig_height = 13.4, 16.9
    axis_inches = 4.95
    left = 1.25 / fig_width
    right_left = (1.25 + axis_inches + 1.00) / fig_width
    bottom = 3.45 / fig_height
    top_bottom = (3.45 + axis_inches + 2.05) / fig_height
    width, height = axis_inches / fig_width, axis_inches / fig_height
    fig = plt.figure(figsize=(fig_width, fig_height))
    fly = fig.add_axes([left, top_bottom, width, height])
    mouse = fig.add_axes([right_left, top_bottom, width, height])
    radius = fig.add_axes([left, bottom, width, height])
    recovery = fig.add_axes([right_left, bottom, width, height])
    axes = np.array([[fly, mouse], [radius, recovery]])
    for ax in axes.ravel():
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(False)

    for _, row in dros.iterrows():
        group = row.fish_group
        xerr, yerr = asymmetric_errors(row)
        fly.errorbar(row.rc_nm, row.q, xerr=xerr, yerr=yerr, fmt=DROS_MARKERS[group], ms=7.2,
                     mfc=DROS_COLORS[group], mec="white", mew=0.65, ecolor=DROS_COLORS[group],
                     elinewidth=1.1, capsize=3.0, capthick=1.0, zorder=3)
        label_x, label_y, alignment = DROS_LABEL_POSITIONS[group]
        fly.annotate(group, (row.rc_nm, row.q), xytext=(label_x, label_y), textcoords="data",
                     fontsize=20, color=DROS_COLORS[group], ha=alignment, va="center", zorder=5)
    fly.set_xlim(100, 320)
    fly.set_ylim(0, 0.45)
    fly.set_xticks([100, 150, 200, 250, 300])
    fly.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    fly.set_xlabel(r"Capture radius $r_c$ (nm)")
    fly.set_ylabel(r"Contact recovery $p_c$")
    panel_heading(fly, "a", "Replicates comparison | 10 kbp")
    add_icon(fly, plt, "fly_twemoji.png")

    mouse_labels = draw_panel_b(mouse, plt, original_b, matched)

    bin_offsets = {"scNanoHi-C|direct_only": -0.7, "Lee_2023_ESC|all": 0.7}
    plotted = 0
    for panel, ax, value_column, low_column, high_column, ylabel, title in [
        ("c", radius, "rc_nm", "rc_ci_low_nm", "rc_ci_high_nm",
         r"Capture radius $r_c$ (nm)", "Capture radius versus bin size"),
        ("d", recovery, "q", "q_ci_low", "q_ci_high",
         r"Contact recovery $p_c$", "Contact recovery versus bin size"),
    ]:
        for bin_size in [5, 25, 30]:
            for key in PROTOCOL_KEYS[1:]:
                group = bin_mesc[bin_mesc.resolution_kb.eq(bin_size) &
                                 bin_mesc.protocol_key.eq(key)].sort_values("series_order")
                within = np.linspace(-0.28, 0.28, len(group)) if len(group) > 1 else np.array([0.0])
                for offset, (_, row) in zip(within, group.iterrows()):
                    plot_errorbar(ax, row, bin_size + bin_offsets[key] + offset, row[value_column],
                                  STUDY_MARKERS[row.study], COLORS[key], size=6.5)
                    plotted += 1
        if panel == "c":
            s_grid = np.linspace(0.5, 33.2, 400)
            ax.plot(s_grid, 31.7 * np.sqrt(s_grid), color="#404040", ls="--", lw=1.8, zorder=2)
            ax.text(0.05, 0.90, r"$r_c = 31.7\,\sqrt{s}$", transform=ax.transAxes,
                    fontsize=22, color="#404040", ha="left", va="center")
        ax.set_xlim(0.5, 33.2)
        ax.set_xticks([5, 10, 15, 20, 25, 30])
        ax.set_xlabel("Bin size (kb)")
        ax.set_ylabel(ylabel)
        lower, upper = bin_mesc[low_column].min(), bin_mesc[high_column].max()
        padding = 0.11 * (upper - lower)
        ax.set_ylim(max(0, lower - padding), upper + padding)
        panel_heading(ax, panel, title)
        add_icon(ax, plt, "mouse_twemoji.png")
    assert plotted == 32

    protocol_handles = [
        plt.Line2D([], [], color=COLORS[key], marker="o", ms=8.0, lw=0,
                   label=PROTOCOL_LABELS[key]) for key in PROTOCOL_KEYS
    ] + [plt.Line2D([], [], color="#7A5195", marker="o", ms=8.0, lw=0,
                    label="Ulianov et al. 2021, scHi-C")]
    study_handles = [
        plt.Line2D([], [], color="#666666", marker=marker, ms=8.0, lw=0,
                   label=STUDY_LABELS[study])
        for study, marker in STUDY_MARKERS.items() if study != "Jensen"
    ] + [plt.Line2D([], [], color="#666666", marker="o", ms=8.0, lw=0,
                    label="Mateo et al. 2019, FISH")]
    fish_handles = [study_handles[0], study_handles[2], study_handles[4], study_handles[1], study_handles[3]]
    fish_legend = fig.legend(handles=fish_handles, loc="upper right", ncol=1, frameon=False,
                             bbox_to_anchor=(0.975, 0.06), handlelength=1.0, columnspacing=0.6,
                             handletextpad=0.4, labelspacing=0.25, fontsize=18, borderaxespad=0.0)
    protocol_legend = fig.legend(handles=protocol_handles, loc="upper left", ncol=1, frameon=False,
                                 bbox_to_anchor=(0.060, 0.06), handlelength=1.0, columnspacing=0.6,
                                 handletextpad=0.4, labelspacing=0.25, fontsize=18, borderaxespad=0.0)
    fig.canvas.draw()
    xlabel_bottom = radius.xaxis.get_label().get_window_extent().y0
    legend_y = xlabel_bottom / fig.get_window_extent().height - 0.040
    fish_legend.set_bbox_to_anchor((0.975, legend_y))
    protocol_legend.set_bbox_to_anchor((0.060, legend_y))
    fig.canvas.draw()
    for index, ax in enumerate(axes.ravel()):
        bbox = ax.get_window_extent()
        assert np.isclose(bbox.width, bbox.height, rtol=1e-6), (index, bbox.width, bbox.height)
    from matplotlib.text import Text
    renderer = fig.canvas.get_renderer()
    # Annotation.get_window_extent() also bounds the connector arrow; labels
    # may legitimately have crossing connector bounding boxes. Test text only.
    label_boxes = [Text.get_window_extent(label, renderer=renderer) for label in mouse_labels]
    for index, first in enumerate(label_boxes):
        for second in label_boxes[index + 1:]:
            assert not first.overlaps(second), "Overlapping labels in panel b"
    legend_boxes = [legend.get_window_extent() for legend in (fish_legend, protocol_legend)]
    assert not legend_boxes[0].overlaps(legend_boxes[1]), "Overlapping legend blocks"
    for legend_box in legend_boxes:
        assert legend_box.y0 >= 0 and legend_box.x0 >= 0 and legend_box.x1 <= fig.get_window_extent().x1

    export_source_data(dros, bin_mesc, original_b, matched)
    paths = {}
    for extension in ["png", "pdf", "svg"]:
        path = OUTPUT_DIR / f"fig3_dros_mouse.{extension}"
        fig.savefig(path, dpi=600 if extension == "png" else None)
        paths[extension] = path
    fig.savefig(OUTPUT_DIR / "fig3_dros_mouse_preview.png", dpi=160)
    plt.close(fig)
    print("Saved Figure 3 in", OUTPUT_DIR)
    print(f"Panel b: {int(matched.depth.iloc[0])} unique off-diagonal pairs/cell; "
          f"{int(matched.n_bootstrap.iloc[0])} bootstrap repetitions; solid=matched, dashed=original.")
    for key in PROTOCOL_KEYS:
        estimate = matched[matched.dataset.eq(DATASET_BY_PROTOCOL[key])].iloc[0]
        print(f"  {DIRECT_LABELS[key]}: n={int(estimate.n_cells)}, r_c={estimate.r_c_nm:.3f} nm, "
              f"p_c={estimate.p_c:.6f}, acceptance={estimate.bootstrap_acceptance:.4f}")


if __name__ == "__main__":
    main()
