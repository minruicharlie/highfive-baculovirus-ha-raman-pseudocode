from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[2]
SOURCE_DATA = ROOT / "source_data"
DEFAULT_OUTPUT = ROOT / "results" / "figures"

FIGURE6_A = SOURCE_DATA / "figures" / "figure6A_pat_process_state_trajectories_source.csv"
FIGURE6_B = SOURCE_DATA / "figures" / "figure6B_ha_release_retention_gap_source.csv"
FIGURE6_C = SOURCE_DATA / "figures" / "figure6C_event_lead_time_source.csv"
S2_ZSCORES = SOURCE_DATA / "supplementary_figure_s2" / "Supplementary_Figure_S2_batch_heterogeneity_zscores.csv"

BLACK = "#1F1F1F"
GRID = "#D8DFE8"
EVENT_LINE = "#AAB8C8"
INOC_RED = "#D77A7A"
ASSAY_TIME = "#C9D1DD"

INDICATOR_COLORS = {
    "VCD": "#2F77B4",
    "Via": "#2E8B57",
    "Dim": "#7B5CD6",
    "Metabolic burden": "#4D5A6A",
    "tHA": "#CC5A1A",
    "eHA": "#D83C91",
}

BAR_COLORS = {
    "Dim peak": "#7B5CD6",
    "Via <90%": "#2E8B57",
    "tHA >=8 step": "#CC5A1A",
    "eHA >=5 step": "#D83C91",
    "Gln <=2.5 mM": "#4D5A6A",
    "tHA plateau": "#CC5A1A",
}

EVENT_LABELS = {
    "Dim peak": "Dim peak",
    "Via <90%": "Via <90%",
    "tHA >=8 step": "tHA>=8",
    "eHA >=5 step": "eHA>=5",
    "Gln <=2.5 mM": "Gln depletion",
    "tHA plateau": "tHA plateau",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.facecolor": "white",
        }
    )


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.045,
        1.10,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=13,
        fontweight="normal",
        color=BLACK,
        clip_on=False,
    )


def style_axis(ax: plt.Axes) -> None:
    ax.grid(color=GRID, linewidth=0.8, alpha=0.55)
    ax.tick_params(length=3.0, color=BLACK)


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing source-data file: {path.relative_to(ROOT)}")
    return pd.read_csv(path)


def numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(frame[column], errors="coerce")


def event_times(events: pd.DataFrame) -> dict[str, float]:
    return {
        str(row.event): float(row.pat_event_time_h_after_inoculation)
        for row in events.itertuples(index=False)
        if pd.notna(row.pat_event_time_h_after_inoculation)
    }


def plot_pat_trajectories(ax: plt.Axes, trajectories: pd.DataFrame, events: pd.DataFrame) -> None:
    order = ["VCD", "Via", "Dim", "Metabolic burden", "tHA", "eHA"]
    for indicator in order:
        sub = trajectories[trajectories["indicator"].astype(str).eq(indicator)].copy()
        if sub.empty:
            continue
        sub = sub.sort_values("post_inoculation_h")
        ax.plot(
            numeric(sub, "post_inoculation_h"),
            numeric(sub, "normalized_value"),
            color=INDICATOR_COLORS[indicator],
            linewidth=1.35,
            label=indicator,
        )

    ax.axvline(0, color=INOC_RED, linestyle=":", linewidth=0.95)
    times = event_times(events)
    for event in ["Dim peak", "tHA >=8 step", "eHA >=5 step"]:
        t = times.get(event)
        if t is None:
            continue
        ax.axvline(t, color=EVENT_LINE, linestyle="--", linewidth=0.9)
        ax.text(
            t,
            1.275,
            EVENT_LABELS[event],
            rotation=90,
            ha="center",
            va="top",
            fontsize=8.4,
            color="#687386",
        )

    ax.set_xlim(-10, 220)
    ax.set_ylim(-0.03, 1.30)
    ax.set_xlabel("Time after baculovirus inoculation (h)")
    ax.set_ylabel("Normalized online indicator")
    ax.legend(frameon=False, loc="center right", bbox_to_anchor=(0.97, 0.47), fontsize=8.4)
    panel_label(ax, "A")
    style_axis(ax)


def plot_ha_gap(ax: plt.Axes, ha_gap: pd.DataFrame, events: pd.DataFrame) -> None:
    ha_gap = ha_gap.sort_values("post_inoculation_h")
    x = numeric(ha_gap, "post_inoculation_h")
    ax.plot(x, numeric(ha_gap, "tHA_smoothed"), color=INDICATOR_COLORS["tHA"], linewidth=1.45, label="tHA")
    ax.plot(x, numeric(ha_gap, "eHA_smoothed"), color=INDICATOR_COLORS["eHA"], linewidth=1.45, label="eHA")
    ax.plot(x, numeric(ha_gap, "tHA_minus_eHA_gap"), color="#3E4B5C", linewidth=1.2, linestyle="--", label="tHA-eHA gap")

    times = event_times(events)
    gap_time = times.get("tHA >=8 step")
    if gap_time is not None:
        ax.axvline(gap_time, color=EVENT_LINE, linestyle="--", linewidth=0.9)
    gap_idx = numeric(ha_gap, "tHA_minus_eHA_gap").idxmax()
    if pd.notna(gap_idx):
        gx = float(ha_gap.loc[gap_idx, "post_inoculation_h"])
        gy = float(ha_gap.loc[gap_idx, "tHA_minus_eHA_gap"])
        ax.annotate(
            "gap peak",
            xy=(gx, gy),
            xytext=(gx + 16, gy + 1.1),
            arrowprops={"arrowstyle": "->", "color": "#687386", "lw": 0.8},
            color="#687386",
            fontsize=8.6,
        )

    ax.set_xlim(0, 215)
    ax.set_ylim(0, 12.8)
    ax.set_xlabel("Time after baculovirus inoculation (h)")
    ax.set_ylabel("HA readout (log2 step)")
    ax.legend(frameon=False, loc="lower right", fontsize=8.4)
    panel_label(ax, "B")
    style_axis(ax)


def plot_lead_time(ax: plt.Axes, events: pd.DataFrame) -> None:
    events = events.copy()
    events["label"] = events["event"].map(EVENT_LABELS).fillna(events["event"])
    x = np.arange(len(events))
    to_sample = numeric(events, "lead_time_gain_h")
    assay = numeric(events, "offline_assay_turnaround_h")
    total = numeric(events, "lead_time_gain_to_result_h")
    colors = [BAR_COLORS.get(str(event), "#64748B") for event in events["event"]]

    ax.bar(x, to_sample, color=colors, width=0.66, label="To next sample")
    ax.bar(x, assay, bottom=to_sample, color=ASSAY_TIME, width=0.66, label="Offline assay time")
    for xi, yi in zip(x, total):
        ax.text(xi, yi + 0.45, f"{yi:.1f}", ha="center", va="bottom", fontsize=8.8, color="#3A3A3A")

    ax.set_xticks(x)
    ax.set_xticklabels(events["label"], rotation=35, ha="right")
    ax.set_ylim(0, max(25.0, float(total.max()) + 3.0))
    ax.set_ylabel("Lead-time to offline result (h)")
    ax.set_xlabel("Retrospective process event")
    ax.legend(
        handles=[
            Patch(facecolor="#5A667A", label="To next sample"),
            Patch(facecolor=ASSAY_TIME, label="Offline assay time"),
        ],
        frameon=False,
        loc="upper left",
        fontsize=8.4,
    )
    panel_label(ax, "C")
    style_axis(ax)


def make_figure6(output_dir: Path) -> Path:
    trajectories = read_csv(FIGURE6_A)
    ha_gap = read_csv(FIGURE6_B)
    events = read_csv(FIGURE6_C)

    fig, axes = plt.subplots(1, 3, figsize=(18.6, 4.7))
    plot_pat_trajectories(axes[0], trajectories, events)
    plot_ha_gap(axes[1], ha_gap, events)
    plot_lead_time(axes[2], events)
    fig.subplots_adjust(left=0.055, right=0.992, top=0.88, bottom=0.25, wspace=0.30)

    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / "Figure6_PAT_application_case.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_supplementary_figure_s2(output_dir: Path) -> Path:
    zscores = read_csv(S2_ZSCORES).sort_values("display_order")
    meta_cols = ["display_order", "display_batch", "original_batch_id", "Batch", "Set"]
    feature_cols = [c for c in zscores.columns if c not in meta_cols]
    data = zscores[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    masked = np.ma.masked_invalid(data)

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#D5D5D5")
    norm = TwoSlopeNorm(vmin=-2.0, vcenter=0.0, vmax=2.0)

    fig, ax = plt.subplots(figsize=(14.8, 5.2))
    image = ax.imshow(masked, aspect="auto", cmap=cmap, norm=norm)
    ax.set_xticks(np.arange(len(feature_cols)))
    ax.set_xticklabels(feature_cols, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(np.arange(len(zscores)))
    ax.set_yticklabels(zscores["display_batch"].astype(str))
    ax.tick_params(axis="both", length=0)

    for y, x in np.argwhere(~np.isfinite(data)):
        ax.text(x, y, "NA", ha="center", va="center", color="#566070", fontsize=9.5)

    independent = zscores["Set"].astype(str).str.lower().eq("independent test").to_numpy()
    for idx in np.where(independent)[0]:
        ax.add_patch(Rectangle((-0.5, idx - 0.5), len(feature_cols), 1.0, fill=False, edgecolor=BLACK, linewidth=1.55))

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.25)
        spine.set_color(BLACK)

    colorbar = fig.colorbar(image, ax=ax, fraction=0.026, pad=0.014)
    colorbar.set_label("Batch-wise z-score")
    fig.text(0.012, 0.942, "S2", ha="left", va="top", fontsize=20, fontweight="bold")
    fig.subplots_adjust(left=0.15, right=0.92, top=0.86, bottom=0.32)

    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / "Supplementary_Figure_S2_batch_heterogeneity_map.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def write_figure_index(output_dir: Path, paths: list[Path]) -> Path:
    index = pd.DataFrame(
        {
            "figure": [path.name for path in paths],
            "path": [relative_or_absolute(path) for path in paths],
        }
    )
    out = output_dir / "pat_application_figure_index.csv"
    index.to_csv(out, index=False, encoding="utf-8-sig")
    return out


def relative_or_absolute(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def main() -> None:
    parser = argparse.ArgumentParser(description="Render public-source PAT application figures.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Directory for rendered PNG files; defaults to results/figures.",
    )
    args = parser.parse_args()

    setup_style()
    output_dir = args.output_dir.resolve()
    paths = [make_figure6(output_dir), make_supplementary_figure_s2(output_dir)]
    index = write_figure_index(output_dir, paths)
    for path in paths + [index]:
        print(relative_or_absolute(path))


if __name__ == "__main__":
    main()
