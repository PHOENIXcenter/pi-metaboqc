"""Draw batch detection, feature routes and study-sample evidence at their
rendered sizes.
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.patches as mpatches
from matplotlib.path import Path
import numpy as np
import pandas as pd

from .. import plot_utils as pu


@dataclass(frozen=True)
class _FlowNode:
    key: str
    column: int
    row: int
    text: str
    color: str = "white"
    diagnostic: bool = False


def _draw_nodes(ax, nodes, edges, compact):
    """Measure each text line in display pixels, then size boxes and route
    arrows.
    """
    title_size, body_size = (6.5, 5.5) if compact else (9.5, 8.0)
    renderer = pu._figure_renderer(ax.figure)
    pixel = ax.figure.dpi / 72
    pad_x, pad_y, line_gap = 4 * pixel, 3 * pixel, 1.5 * pixel
    artists = {}
    widths, heights = {}, {}
    for node in nodes:
        lines = []
        for i, label in enumerate(node.text.splitlines()):
            artist = ax.text(
                0,
                0,
                label,
                ha="center",
                va="center",
                fontsize=title_size if i == 0 else body_size,
                fontweight="semibold" if i == 0 else "normal",
                color=pu.get_contrast_color(node.color),
                zorder=4,
            )
            lines.append((artist, artist.get_window_extent(renderer)))
        artists[node.key] = lines
        widths[node.key] = max(box.width for _, box in lines) + 2 * pad_x
        heights[node.key] = (
            sum(box.height for _, box in lines)
            + (len(lines) - 1) * line_gap
            + 2 * pad_y
        )

    # The evidence row has its own column widths. Quality outcomes align
    # directly
    # above/below the gate that produced them.
    column_centers = {}
    for diagnostic in (False, True):
        group = [n for n in nodes if (n.row == 3) == diagnostic]
        if not group:
            continue
        cols = sorted({n.column for n in group})
        col_widths = [
            max(widths[n.key] for n in group if n.column == c) for c in cols
        ]
        gap = max(
            5 * pixel, (ax.bbox.width - sum(col_widths)) / (len(cols) + 1)
        )
        left = (ax.bbox.width - sum(col_widths) - gap * (len(cols) - 1)) / 2
        for col, width in zip(cols, col_widths):
            column_centers[diagnostic, col] = left + width / 2
            left += width + gap
    rows = sorted({n.row for n in nodes})
    row_heights = [
        max(heights[n.key] for n in nodes if n.row == r) for r in rows
    ]
    gap = max(5 * pixel, (ax.bbox.height - sum(row_heights)) / (len(rows) + 1))
    top = (ax.bbox.height + sum(row_heights) + gap * (len(rows) - 1)) / 2
    row_centers = {}
    for row, height in zip(rows, row_heights):
        row_centers[row] = top - height / 2
        top -= height + gap

    # Use axes-relative coordinates to keep the text, boxes and arrows together
    # when the surrounding dashboard is moved by Patchworklib.
    sx, sy = ax.bbox.width, ax.bbox.height
    boxes = {}
    for node in nodes:
        x, y = column_centers[node.row == 3, node.column], row_centers[node.row]
        width, height = widths[node.key], heights[node.key]
        boxes[node.key] = (x, y, width, height)
        ax.add_patch(
            mpatches.FancyBboxPatch(
                ((x - width / 2) / sx, (y - height / 2) / sy),
                width / sx,
                height / sy,
                boxstyle="round,pad=0,rounding_size=0.009",
                transform=ax.transAxes,
                facecolor=node.color,
                edgecolor="#455868" if node.diagnostic else "black",
                linestyle="--" if node.diagnostic else "-",
                linewidth=pu.DEFAULT_AXIS_LINEWIDTH,
                zorder=3,
                clip_on=False,
            )
        )
        top = y + height / 2 - pad_y
        for artist, box in artists[node.key]:
            artist.set_transform(ax.transAxes)
            artist.set_position((x / sx, (top - box.height / 2) / sy))
            top -= box.height + line_gap

    for source, target, vertical in edges:
        x1, y1, w1, h1 = boxes[source]
        x2, y2, w2, h2 = boxes[target]
        if vertical:
            direction = 1 if y2 > y1 else -1
            start = (x1, y1 + direction * h1 / 2)
            end = (x2, y2 - direction * h2 / 2)
            mid = (start[1] + end[1]) / 2
            vertices = [start, (start[0], mid), (end[0], mid), end]
        else:
            start, end = (x1 + w1 / 2, y1), (x2 - w2 / 2, y2)
            mid = (start[0] + end[0]) / 2
            vertices = [start, (mid, start[1]), (mid, end[1]), end]
        path = Path(np.asarray(vertices) / [sx, sy])
        ax.add_patch(
            mpatches.FancyArrowPatch(
                path=path,
                transform=ax.transAxes,
                arrowstyle="-|>",
                color="gray",
                lw=pu.DEFAULT_GUIDE_LINEWIDTH,
                mutation_scale=7 if compact else 10,
                zorder=2,
                clip_on=False,
            )
        )


class FilteringFlowchartMixin:
    """Draw the decisions and feature counts for each filtering route."""

    def _plot_mv_filtering_flowchart(
        self,
        df,
        ax,
        mnar_group_mv_tol,
        mnar_qc_mv_tol,
        active_base_tol,
        has_group_info,
        mnar_intensity_pct=0.1,
        margin_left=0.0,
        margin_right=0.0,
        margin_top=0.0,
        margin_bottom=0.0,
        compact=False,
        global_mv_tol=None,
    ):
        """Draw the analytical gates and a separate branch for the study-sample
        tests.
        """
        df = self._route_tracking(df)
        statuses = df["Stage1_Status"].astype(str)
        group_mask = df.get(
            "Group_Rescue_Flag", statuses.str.contains("Group")
        ).astype(bool)
        qc_mask = df.get("QC_Rescue_Flag", statuses.str.contains("QC")).astype(
            bool
        )
        group_only = (group_mask & ~qc_mask).sum()
        dual = (group_mask & qc_mask).sum()
        qc_only = (qc_mask & ~group_mask).sum()
        color_s = pu.get_equivalent_hex(pu.PRIMARY_ACCENT_COLOR, alpha=0.5)
        color_d = "#f1f5f8"
        ax.axis("off")
        ax.set_xlim(-margin_left, 1 + margin_right)
        ax.set_ylim(-margin_bottom, 1 + margin_top)

        has_batch_gate = "Batch_Absence_Excluded" in df
        batch_excluded = (
            int(df["Batch_Absence_Excluded"].sum()) if has_batch_gate else 0
        )
        # The exclusive endpoints account for all features entering MV
        # filtering.
        other_excluded = int(statuses.eq("INVALID").sum()) - batch_excluded
        counts_header = f"Input features\n(n={len(df)})"
        if global_mv_tol is not None:
            counts_header += f"\nGlobal MV <= {global_mv_tol:.0%}"
        nodes = [_FlowNode("raw", 0, 1, counts_header)]
        edges = []
        last = "raw"
        col = 1
        if has_batch_gate:
            exclude = df["Batch_Absence_Policy"].eq("exclude").all()
            remaining = len(df) - batch_excluded
            nodes.append(
                _FlowNode(
                    "batch", col, 1, f"Batch detection\nContinue: {remaining}"
                )
            )
            flag = (
                f"Excluded: {batch_excluded}"
                if exclude
                else f"Flagged: {df['Batch_Absence_Flag'].sum()}"
            )
            nodes.append(
                _FlowNode(
                    "absent",
                    col,
                    0,
                    f"Zero detections\nQC + study samples\nin ≥1 batch\n{flag}",
                    "tab:gray" if exclude else color_d,
                    diagnostic=not exclude,
                )
            )
            edges.extend([("raw", "batch", False), ("batch", "absent", True)])
            last, col = "batch", col + 1
        if has_group_info:
            group_tol = (
                active_base_tol
                if mnar_group_mv_tol is None
                else mnar_group_mv_tol
            )
            nodes.append(
                _FlowNode(
                    "group",
                    col,
                    1,
                    "Group Rescue\n"
                    f"Max MV >= {group_tol:.0%}\nMin MV <= "
                    f"{active_base_tol:.0%}",
                )
            )
            detail = (
                f"Group only: {group_only}\nGroup + QC: {dual}"
                if dual
                else f"(n={group_only})"
            )
            nodes.append(
                _FlowNode(
                    "s_group", col, 0, f"S-route Group\n{detail}", color_s
                )
            )
            edges.extend([(last, "group", False), ("group", "s_group", True)])
            last, col = "group", col + 1
        intensity = pu.format_percentile_label(mnar_intensity_pct)
        qc_check = (
            f"QC Rescue\nQC MV > {mnar_qc_mv_tol:.0%}\nQC intensity <= "
            f"{intensity}"
        )
        if has_group_info:
            qc_check += f"\nMin group MV <= {active_base_tol:.0%}"
        nodes.append(_FlowNode("qc", col, 1, qc_check))
        s_qc = "S-route QC only" if dual else "S-route QC"
        nodes.append(
            _FlowNode("s_qc", col, 0, f"{s_qc}\n(n={qc_only})", color_s)
        )
        edges.extend([(last, "qc", False), ("qc", "s_qc", True)])
        col += 1
        check = (
            f"R-route Eligibility\nMin group MV <= {active_base_tol:.0%}"
            if has_group_info
            else f"QC MV Check\nQC MV <= {active_base_tol:.0%}"
        )
        nodes.extend(
            [
                _FlowNode("check", col, 1, check),
                _FlowNode(
                    "r",
                    col + 1,
                    1,
                    f"R-route\n(n={statuses.eq('R-route').sum()})",
                    pu.PRIMARY_ACCENT_COLOR,
                ),
                _FlowNode(
                    "invalid",
                    col,
                    0,
                    f"Excluded\n(n={other_excluded})",
                    "tab:gray",
                ),
            ]
        )
        edges.extend(
            [
                ("qc", "check", False),
                ("check", "r", False),
                ("check", "invalid", True),
            ]
        )

        joint = (
            df.get("joint_test_routing", pd.Series(dtype=bool)).eq(True).any()
        )
        if (
            "Subject_Missingness_Evidence" in df
            or joint
            and "subject_test_group" in df
        ):
            use = (
                "Joint-test imputation groups"
                if joint
                else "Annotations for review"
            )
            nodes.extend(
                [
                    _FlowNode(
                        "subjects",
                        0,
                        3,
                        "Study samples\nScreen observed and\nmissing "
                        "intensities",
                        color_d,
                        True,
                    ),
                    _FlowNode(
                        "tests",
                        1,
                        3,
                        "Distribution evidence\nKS: fit to a left-truncated "
                        "reference\n"
                        "Cucconi: shifts in location or scale",
                        color_d,
                        True,
                    ),
                    _FlowNode(
                        "bh",
                        2,
                        3,
                        f"{use}\nBH per test; reject at q ≤ 0.05",
                        color_d,
                        True,
                    ),
                ]
            )
            edges.extend(
                [
                    ("raw", "subjects", True),
                    ("subjects", "tests", False),
                    ("tests", "bh", False),
                ]
            )
        elif "Subject_Missingness_Evidence" not in df:
            nodes.append(
                _FlowNode(
                    "no_tests",
                    0,
                    3,
                    "Study-sample evidence\nPaired KS / Cucconi results "
                    "unavailable",
                    color_d,
                    True,
                )
            )
        _draw_nodes(ax, nodes, edges, compact)
