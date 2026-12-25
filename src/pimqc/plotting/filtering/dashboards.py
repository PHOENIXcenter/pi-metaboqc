"""Dashboard composition for both filtering stages.

Standard and experimental manuscript layouts are assembled here from the
diagnostic panels and filtering flowchart defined in sibling modules.
"""

from __future__ import annotations

import pandas as pd
from loguru import logger

from ...core.routes import normalize_route_labels
from .. import plot_utils as pu


class FilteringDashboardMixin:
    """Assemble standard and experimental filtering dashboards."""

    @staticmethod
    def _has_joint_subject_groups(tracking):
        return "subject_test_group" in tracking and (
            "Subject_Missingness_Evidence" in tracking
            or (
                "joint_test_routing" in tracking
                and tracking["joint_test_routing"].eq(True).any()
            )
        )

    def _plot_subject_route_evidence(self, tracking, ax):
        """Cross-tabulate quality routes with paired Subject evidence for all
        features.
        """
        source = (
            tracking["quality_route"]
            if "quality_route" in tracking
            else tracking["Stage1_Status"]
        )
        route = normalize_route_labels(source, strict=False)
        route = route.where(
            route.isin(["R-route", "S-route", "INVALID"]), "Unknown"
        )
        if self._has_joint_subject_groups(tracking):
            labels = {
                "subject_complete": "Complete",
                "dual_rejection": "KS + Cucconi\nreject",
                "ks_only": "KS\nonly",
                "cucconi_only": "Cucconi\nonly",
                "dual_nonrejection": "Neither\nrejects",
                "undetermined": "Undetermined",
            }
            groups = (
                tracking["subject_test_group"]
                .astype(object)
                .fillna("undetermined")
            )
            group_labels = groups.map(labels).fillna("Undetermined")
            rows = ["R-route", "S-route", "Excluded"]
            if route.eq("Unknown").any():
                rows.append("Unknown")
            counts = pd.crosstab(
                route.replace("INVALID", "Excluded"), group_labels
            )
            counts = counts.reindex(
                index=rows, columns=list(labels.values()), fill_value=0
            )
            counts.loc["Total"] = counts.sum()
            counts["Total"] = counts.sum(axis=1)
            valid = groups.isin(
                [
                    "dual_rejection",
                    "ks_only",
                    "cucconi_only",
                    "dual_nonrejection",
                ]
            )
            pu.plot_audit_counts(
                ax,
                counts,
                "Quality route",
                "Feature counts by quality route and actual-sample test "
                "outcome",
                f"{len(tracking):,} features  ·  {valid.sum():,} valid KS / "
                "Cucconi pairs"
                "  ·  BH q ≤ 0.05 per test",
            )
            widths = (0.15, 0.11, 0.135, 0.09, 0.11, 0.115, 0.185, 0.105)
            for (_, column), cell in ax.tables[0].get_celld().items():
                cell.set_width(widths[column])
            return ax
        labels = {
            "no_missing_subject": "Complete",
            "dual_reference_rejection": "Both reject",
            "dual_reference_not_rejected": "Neither\nrejects",
            "discordant": "Discordant",
            "insufficient_evidence": "Insufficient",
            "no_detected_missingness_dependence": "Not\nselected",
            "no_subject_samples": "No Subject",
        }
        evidence = (
            tracking["Subject_Missingness_Evidence"]
            .map(labels)
            .fillna("Unknown")
        )
        table = pd.crosstab(route.replace("INVALID", "Excluded"), evidence)
        rows = ["R-route", "S-route", "Excluded"]
        if "Unknown" in table.index:
            rows.append("Unknown")
        columns = list(labels.values())[:5]
        columns.extend(
            label
            for label in ["Not\nselected", "No Subject", "Unknown"]
            if label in table.columns
        )
        table = table.reindex(index=rows, columns=columns, fill_value=0)
        table["Total"] = table.sum(axis=1)
        paired = evidence.isin(
            ["Both reject", "Neither\nrejects", "Discordant"]
        ).sum()
        known_missing = evidence.isin(
            [
                "Both reject",
                "Neither\nrejects",
                "Discordant",
                "Insufficient",
                "Not\nselected",
            ]
        )
        if evidence.eq("No Subject").all():
            missing_text = "no Subject samples"
        elif "Unknown" in columns:
            missing_text = "Subject missingness count unavailable"
        else:
            missing_text = (
                f"{int(known_missing.sum()):,} with actual-sample gaps"
            )
        return pu.plot_audit_counts(
            ax,
            table,
            "Quality route",
            "Quality route and actual-sample KS / Cucconi evidence",
            f"{len(tracking):,} features  ·  {missing_text}  ·  "
            f"{int(paired):,} valid pairs  ·  BH q ≤ 0.05 per test",
        )

    def plot_mv_filtering_dashboard(
        self,
        tracking_df: pd.DataFrame,
        active_base_tol: float,
        mnar_group_mv_tol: float | None = None,
        mnar_qc_mv_tol: float = 0.2,
        mnar_int_threshold: float | None = None,
        mnar_intensity_pct: float = 0.1,
        threshold_details: bool = True,
    ) -> object | None:
        """Assemble the high-missing-value filtering dashboard.

        The layout adapts to biological-group metadata and combines sample
        filtering, rescue diagnostics, R-route eligibility, and the stage
        decision flowchart.
        """
        try:
            import patchworklib as pw
        except ImportError:
            return None

        pw.clear()

        # Initialize data copy and evaluate the three orthogonal layout states.
        tracking = self._route_tracking(tracking_df)
        df_curr = tracking
        has_group_info = self.payload.biological_groups_available and (
            "Max_Group_MV_Pct" in df_curr.columns
        )

        sample_track = self.audit_tables.get("sample_tracking", pd.DataFrame())
        sample_filter_status = self.payload.sample_filter_status
        feature_mv_skipped = (
            self.payload.stage_status == "skipped"
            or not self.payload.missing_values_detected
        )

        if feature_mv_skipped:
            if not threshold_details and self._has_joint_subject_groups(
                tracking
            ):
                ax = pw.Brick(
                    figsize=(pu.DASHBOARD_TARGET_WIDTH_IN, 1.70),
                    label="subject_route_evidence",
                )
                return self._plot_subject_route_evidence(tracking, ax)
            logger.info(
                "Feature MV filtering was skipped; no dashboard is produced."
            )
            return None

        has_evidence = (
            "Subject_Missingness_Evidence" in tracking
            or self._has_joint_subject_groups(tracking)
        )
        if has_evidence and not threshold_details:
            # Explicit compact view for callers requesting the evidence plot.
            ax_flow = pw.Brick(
                figsize=(pu.DASHBOARD_TARGET_WIDTH_IN, 2.65), label="flowchart"
            )
            self._plot_mv_filtering_flowchart(
                df_curr,
                ax_flow,
                mnar_group_mv_tol,
                mnar_qc_mv_tol,
                active_base_tol,
                has_group_info,
                mnar_intensity_pct,
                compact=True,
                global_mv_tol=self.payload.global_mv_tolerance,
            )
            ax_evidence = pw.Brick(
                figsize=(pu.DASHBOARD_TARGET_WIDTH_IN, 1.42),
                label="subject_route_evidence",
            )
            self._plot_subject_route_evidence(tracking, ax_evidence)
            composed = pw.vstack(
                ax_flow,
                ax_evidence,
                direction="b",
                margin=0.12,
                adjust_width=False,
                adjust_height=False,
            )
            return self._finalize_article_dashboard(composed)

        has_sample_diagnostic = (
            sample_filter_status == "completed" and not sample_track.empty
        )
        layout_width = (
            16.0
            if has_group_info and has_sample_diagnostic
            else (12.0 if has_group_info or has_sample_diagnostic else 8.0)
        )
        ax_sample = None
        if has_sample_diagnostic:
            ax_sample = pw.Brick(
                figsize=pu.dashboard_brick_size(4.0, 4.0, layout_width),
                label="sample_mv",
            )
            self._plot_sample_mv_stripplot(
                sample_track,
                self.payload.sample_mv_tolerance,
                ax=ax_sample,
                article_compact=True,
            )

        # Dynamic layout assembly based on biological grouping
        if has_group_info:
            ax_flow = pw.Brick(
                figsize=(pu.DASHBOARD_TARGET_WIDTH_IN, 2.35),
                label="flowchart",
            )
            self._plot_mv_filtering_flowchart(
                df=df_curr,
                ax=ax_flow,
                mnar_group_mv_tol=mnar_group_mv_tol,
                mnar_qc_mv_tol=mnar_qc_mv_tol,
                active_base_tol=active_base_tol,
                global_mv_tol=self.payload.global_mv_tolerance,
                has_group_info=True,
                mnar_intensity_pct=mnar_intensity_pct,
                compact=True,
                margin_right=0.0,
            )

            # Subplot S1: Group Rescue Scatter
            ax_group_rescue = pw.Brick(
                figsize=pu.dashboard_brick_size(4.0, 4.0, layout_width),
                label="s1",
            )
            self._plot_group_rescue_scatter(
                df_curr,
                "Max_Group_MV_Pct",
                "Min_Group_MV_Pct",
                mnar_group_mv_tol,
                active_base_tol,
                ax_group_rescue,
                "Group-level S-route Rescue",
                article_compact=True,
            )
            # Cascade remaining features downward
            mask_group = df_curr["Stage1_Status"].str.contains("Group")
            df_curr = df_curr[~mask_group]

            # Subplot S2: QC Rescue Scatter
            ax_qc_rescue = pw.Brick(
                figsize=pu.dashboard_brick_size(4.0, 4.0, layout_width),
                label="s2",
            )
            self._plot_qc_rescue_scatter(
                df_curr,
                mnar_qc_mv_tol,
                mnar_int_threshold,
                ax_qc_rescue,
                "QC-level S-route Rescue",
                mnar_intensity_pct=mnar_intensity_pct,
                article_compact=True,
            )
            # Cascade remaining features downward
            mask_qc = df_curr["Stage1_Status"].str.contains("QC")
            df_curr = df_curr[~mask_qc]

            # Subplot S3: Base Threshold Check Histogram
            ax_base_check = pw.Brick(
                figsize=pu.dashboard_brick_size(4.0, 4.0, layout_width),
                label="s3",
            )
            self._plot_cutoff_histogram(
                df_curr,
                "Min_Group_MV_Pct",
                "Stage1_Status",
                active_base_tol,
                {
                    "R-route": pu.PRIMARY_ACCENT_COLOR,
                    "INVALID": pu.NEUTRAL_COLOR,
                },
                ["R-route", "INVALID"],
                ax_base_check,
                ("R-route Eligibility Check"),
                "Min Group-level MV (%)",
                article_compact=True,
            )

            if ax_sample is not None:
                diagnostics = (
                    ax_sample | ax_group_rescue | ax_qc_rescue | ax_base_check
                )
            else:
                diagnostics = ax_group_rescue | ax_qc_rescue | ax_base_check

        else:
            diagnostic_width = 4.0

            # The flowchart spans the available feature-only or combined row.
            ax_flow = pw.Brick(
                figsize=(pu.DASHBOARD_TARGET_WIDTH_IN, 2.35),
                label="flowchart",
            )
            self._plot_mv_filtering_flowchart(
                df=df_curr,
                ax=ax_flow,
                mnar_group_mv_tol=None,
                mnar_qc_mv_tol=mnar_qc_mv_tol,
                active_base_tol=active_base_tol,
                global_mv_tol=self.payload.global_mv_tolerance,
                has_group_info=False,
                mnar_intensity_pct=mnar_intensity_pct,
                compact=True,
            )

            # Subplot S2: QC Rescue Scatter (Acts as Step 1 here)
            ax_qc_rescue = pw.Brick(
                figsize=pu.dashboard_brick_size(
                    diagnostic_width,
                    4.0,
                    layout_width,
                ),
                label="s2",
            )
            self._plot_qc_rescue_scatter(
                df_curr,
                mnar_qc_mv_tol,
                mnar_int_threshold,
                ax_qc_rescue,
                "QC-level S-route Rescue",
                mnar_intensity_pct=mnar_intensity_pct,
                article_compact=True,
            )
            mask_qc = df_curr["Stage1_Status"].str.contains("QC")
            df_curr = df_curr[~mask_qc]

            # Subplot S3: Base Threshold Check Histogram (Acts as Step 2 here)
            ax_base_check = pw.Brick(
                figsize=pu.dashboard_brick_size(
                    diagnostic_width,
                    4.0,
                    layout_width,
                ),
                label="s3",
            )
            self._plot_cutoff_histogram(
                df_curr,
                "QC_MV_Pct",
                "Stage1_Status",
                active_base_tol,
                {
                    "R-route": pu.PRIMARY_ACCENT_COLOR,
                    "INVALID": pu.NEUTRAL_COLOR,
                },
                ["R-route", "INVALID"],
                ax_base_check,
                "QC-level MV Check",
                "QC-level MV (%)",
                article_compact=True,
                threshold_label="QC MV",
            )

            diagnostics = ax_qc_rescue | ax_base_check
            if ax_sample is not None:
                diagnostics = ax_sample | diagnostics

        return pw.vstack(
            diagnostics,
            ax_flow,
            direction="t",
            margin=0.16,
            adjust_height=False,
        )

    # Manuscript-Only Filtering Dashboards
    def plot_high_mv_filter_article_dashboard(self) -> object | None:
        """Create a compact three-panel summary of high-MV feature screening.

        The three diagnostics show group rescue, QC rescue, and the remaining
        reconstruction route (R-route) from the saved filtering payload.
        S-route denotes special handling after group-pattern or low-intensity
        QC rescue. These are processing routes, not missingness mechanisms.
        This layout remains independent of the standard Stage 1 dashboard.
        """
        try:
            import patchworklib as pw
        except ImportError:
            logger.warning(
                "patchworklib not found. Skipping article dashboard."
            )
            return None

        tracking_df = self.audit_tables.get("stage1_tracking", pd.DataFrame())
        tracking_df = self._route_tracking(tracking_df)
        if (
            self.payload.stage_status == "skipped"
            or not self.payload.missing_values_detected
            or tracking_df.empty
        ):
            logger.warning(
                "Active Stage 1 tracking data are unavailable "
                "for article export."
            )
            return None

        required_columns = {
            "Stage1_Status",
            "Max_Group_MV_Pct",
            "Min_Group_MV_Pct",
            "QC_MV_Pct",
            "Log2_Intensity",
        }
        if not required_columns.issubset(tracking_df.columns):
            logger.warning(
                "High-MV article diagnostics require tracking columns: {}",
                sorted(required_columns - set(tracking_df.columns)),
            )
            return None

        has_group_info = (
            self.payload.biological_groups_available
            and tracking_df["Max_Group_MV_Pct"].notna().any()
            and tracking_df["Min_Group_MV_Pct"].notna().any()
        )
        if not has_group_info:
            logger.warning(
                "Group-level S-route rescue is unavailable; skipping high-MV "
                "article dashboard."
            )
            return None

        mnar_int_threshold = self.payload.mnar_intensity_threshold
        active_base_tol = self.payload.active_base_tolerance
        mnar_group_mv_tol = self.payload.mnar_group_mv_tolerance
        mnar_qc_mv_tol = self.payload.mnar_qc_mv_tolerance
        mnar_intensity_pct = self.payload.mnar_intensity_percentile

        pw.clear()
        # The shared finalizer sets the composed width without scaling text.
        panel_size = pu.article_brick_size(1.72, 1.72)
        ax_group = pw.Brick(figsize=panel_size, label="article_group_rescue")
        ax_qc = pw.Brick(figsize=panel_size, label="article_qc_rescue")
        ax_mar = pw.Brick(figsize=panel_size, label="article_mar_eligibility")

        self._plot_group_rescue_scatter(
            tracking_df,
            "Max_Group_MV_Pct",
            "Min_Group_MV_Pct",
            mnar_group_mv_tol,
            active_base_tol,
            ax_group,
            "Group-Pattern\nS-route",
            article_compact=True,
        )
        self._apply_article_panel_format(ax_group, "Group-Pattern\nS-route")
        # The general annotation solver can place this label below the axes.
        # Keep the article label beside its guide and inside the top edge so
        # the narrow manuscript panel never crosses its x-axis label.
        for annotation in list(ax_group.texts):
            if annotation.get_text().startswith("Max group MV ="):
                text = annotation.get_text()
                fontsize = annotation.get_fontsize()
                annotation.remove()
                ax_group.annotate(
                    text,
                    xy=(mnar_group_mv_tol * 100, 0.97),
                    xycoords=ax_group.get_xaxis_transform(),
                    xytext=(-3, 0),
                    textcoords="offset points",
                    ha="right",
                    va="top",
                    rotation=90,
                    fontsize=fontsize,
                    clip_on=True,
                    zorder=5,
                )
                break

        after_group = tracking_df[
            ~tracking_df["Stage1_Status"].str.contains("Group", na=False)
        ]
        self._plot_qc_rescue_scatter(
            after_group,
            mnar_qc_mv_tol,
            mnar_int_threshold,
            ax_qc,
            "Low-Intensity QC\nS-route",
            mnar_intensity_pct=mnar_intensity_pct,
            article_compact=True,
        )
        self._apply_article_panel_format(ax_qc, "Low-Intensity QC\nS-route")

        after_qc = after_group[
            ~after_group["Stage1_Status"].str.contains("QC", na=False)
        ]
        self._plot_cutoff_histogram(
            after_qc,
            "Min_Group_MV_Pct",
            "Stage1_Status",
            active_base_tol,
            {"R-route": pu.PRIMARY_ACCENT_COLOR, "INVALID": pu.NEUTRAL_COLOR},
            ["R-route", "INVALID"],
            ax_mar,
            "R-route\nEligibility",
            "Min group MV (%)",
            article_compact=True,
        )
        self._apply_article_panel_format(ax_mar, "R-route\nEligibility")

        return self._finalize_article_dashboard(ax_group | ax_qc | ax_mar)

    def plot_quality_filtering_dashboard(self) -> object | None:
        """Assemble the low-quality feature-filtering dashboard.

        The dashboard contains three panels when blank samples are available
        and omits the blank/QC diagnostic otherwise.
        """
        try:
            import patchworklib as pw
        except ImportError:
            logger.warning("patchworklib not found. Skipping dashboard.")
            return None

        pw.clear()

        # Detect if Blank data exists to determine the topology
        blank_mean = self.audit_tables.get("blank_mean")
        has_blanks = blank_mean is not None and not blank_mean.empty

        # Topology A: 1x3 Grid (Blank samples exist)
        if has_blanks:
            layout_width = 12.0
            ax1 = pw.Brick(
                figsize=pu.dashboard_brick_size(4.0, 4.0, layout_width),
                label="qc_blank",
            )
            ax2 = pw.Brick(
                figsize=pu.dashboard_brick_size(4.0, 4.0, layout_width),
                label="qc_rsd",
            )
            ax3 = pw.Brick(
                figsize=pu.dashboard_brick_size(4.0, 4.0, layout_width),
                label="retention",
            )

            self._plot_qc_blank_scatter(ax=ax1, article_compact=True)
            self._plot_rsd_dist(ax=ax2, article_compact=True)
            self._plot_retained_count_steps(ax=ax3, article_compact=True)

            return ax1 | ax2 | ax3

        # Topology B: 1x2 Grid (No Blank samples)
        else:
            layout_width = 8.0
            ax2 = pw.Brick(
                figsize=pu.dashboard_brick_size(4.0, 4.0, layout_width),
                label="qc_rsd",
            )
            ax3 = pw.Brick(
                figsize=pu.dashboard_brick_size(4.0, 4.0, layout_width),
                label="retention",
            )

            self._plot_rsd_dist(ax=ax2, article_compact=True)
            self._plot_retained_count_steps(ax=ax3, article_compact=True)

            return ax2 | ax3

    def plot_low_quality_filter_article_dashboard(self) -> object | None:
        """
        Create a compact three-panel summary of low-quality feature filtering.

        The QC-RSD panel uses the screened features recorded by this run.

        """
        try:
            import patchworklib as pw
        except ImportError:
            logger.warning(
                "patchworklib not found. Skipping article dashboard."
            )
            return None

        blank_mean = self.audit_tables.get("blank_mean")
        screened, _ = self._screened_qc_rsd()
        if blank_mean is None or blank_mean.empty or screened.empty:
            logger.warning(
                "Blank/QC and eligible QC-RSD inputs are required for the "
                "article dashboard."
            )
            return None

        pw.clear()
        # The shared finalizer sets the composed width without scaling text.
        panel_size = pu.article_brick_size(1.72, 1.72)
        ax_blank = pw.Brick(figsize=panel_size, label="article_blank_qc")
        ax_rsd = pw.Brick(figsize=panel_size, label="article_qc_rsd")
        ax_retention = pw.Brick(
            figsize=panel_size, label="article_feature_retention"
        )

        self._plot_qc_blank_scatter(
            ax=ax_blank,
            article_compact=True,
            legend_inside=True,
        )
        self._apply_article_panel_format(ax_blank, "Blank/QC Check")

        self._plot_rsd_dist(
            ax=ax_rsd,
            article_compact=True,
        )
        self._apply_article_panel_format(ax_rsd, "QC-RSD Check")

        self._plot_retained_count_steps(
            ax=ax_retention,
            article_compact=True,
        )
        self._apply_article_panel_format(
            ax_retention, "Feature Retention Across\nFiltering Steps"
        )

        return self._finalize_article_dashboard(
            ax_blank | ax_rsd | ax_retention
        )
