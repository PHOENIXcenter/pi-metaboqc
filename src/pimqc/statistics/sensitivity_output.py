"""Export frozen weight-sensitivity results without refitting stage methods.

The input is the scorecard saved by a stage's AUTO evaluation.  Its component
values, support, eligibility and tie policy remain unchanged.  Exported grid
frequencies describe the declared finite lattice, not probabilities or a
validation of the default weights on other datasets.
"""

from __future__ import annotations

import csv
import json
import shutil
from collections import Counter
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .sensitivity import (
    _configured_candidate_summary,
    analyze_weight_paths,
    analyze_weight_sensitivity,
    resolve_weight_resolution,
    reweight_scorecard,
)


def _empty_analysis(scorecard: Mapping[str, Any]) -> dict[str, Any]:
    """Retain the baseline while explicitly declining a sensitivity sweep."""
    return analyze_weight_sensitivity(scorecard, weight_profiles=[])


def _grid_rows(
    analysis: Mapping[str, Any], scope: str
) -> Iterator[dict[str, Any]]:
    """Stream candidate rows rather than duplicating the full grid in memory."""
    for point_id, point in enumerate(analysis.get("points", [])):
        for candidate in point["candidates"]:
            yield {
                "scope": scope,
                "point_id": point_id,
                "profile": analysis["profile"],
                **{
                    f"weight_{name}": value
                    for name, value in point["weights"].items()
                },
                "winner": point["winner"],
                "margin": point["margin"],
                "method": candidate["method"],
                "eligible": candidate["eligible"],
                "score": candidate["score"],
                "rank": candidate["rank"],
                "selected": candidate["selected"],
            }


def _disk_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Store each numerical analysis once while documenting in-memory
    aliases.
    """
    stored = {
        key: value
        for key, value in payload.items()
        if key not in {"full_simplex", "configured_slice"}
    }
    aliases: dict[str, str | None] = {
        "full_simplex": "analysis"
        if payload.get("analysis") is not None
        else None,
        "configured_slice": None,
    }
    configured = payload.get("configured_slice")
    if configured is payload.get("analysis") and configured is not None:
        aliases["configured_slice"] = "analysis"
    elif configured is not None:
        for index, item in enumerate(payload.get("slices", [])):
            if item.get("contains_baseline"):
                aliases["configured_slice"] = f"slices[{index}].analysis"
                break
    # Preserve aliases on a rendering-only reload of an already compact file.
    if "configured_slice" not in payload and "analysis_aliases" in payload:
        aliases.update(payload["analysis_aliases"])
    stored["analysis_aliases"] = aliases
    stored["storage_format"] = "single-copy-analysis-v1"
    return stored


def _analysis_scopes(payload: Mapping[str, Any]):
    yield payload.get("analysis") or {}, "full_simplex"
    for item in payload.get("slices", []):
        yield item["analysis"], item["name"]


def _externalize_grid_points(payload: dict[str, Any]) -> None:
    """Keep large point tables once in CSV, including for StageResult pickles.

    Patch-region figures only need their scorecard and summary. Two-axis and
    all-weight-fixed figures still use their small inline point sequences.
    """
    for analysis, scope in _analysis_scopes(payload):
        fixed = analysis.get("fixed_weights") or {}
        free = [
            name
            for name in analysis.get("supported_components", [])
            if name not in fixed
        ]
        fixed_only = fixed and np.isclose(sum(fixed.values()), 1)
        if len(free) >= 3 and not fixed_only and analysis.get("point_count", 0):
            analysis.pop("points", None)
            analysis["points_storage"] = "grid_csv"
            analysis["grid_scope"] = scope


def _write_grid_csv(payload, path, columns, source_grid):
    scopes = list(_analysis_scopes(payload))
    external = {
        scope
        for analysis, scope in scopes
        if analysis.get("points_storage") == "grid_csv"
    }
    if external:
        source = Path(source_grid) if source_grid else None
        if source is None or not source.is_file():
            raise FileNotFoundError(
                "Weight-sensitivity point details are stored in Grid.csv; "
                "the source table is required for re-export. Recompute from "
                "the saved scorecard "
                f"if it is unavailable: {source_grid}"
            )
        # A normal rendering-only replay externalizes every populated scope.
        # Keep the existing table, or copy it once when exporting elsewhere.
        populated = {
            scope
            for analysis, scope in scopes
            if analysis.get("point_count", 0)
        }
        if external == populated:
            if source.resolve() != path.resolve():
                shutil.copyfile(source, path)
            return
        if source.resolve() == path.resolve():
            raise ValueError(
                "Mixed inline/external grids must be re-exported to a "
                "different directory."
            )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        if external:
            with source.open(
                "r", encoding="utf-8", newline=""
            ) as source_handle:
                writer.writerows(
                    row
                    for row in csv.DictReader(source_handle)
                    if row["scope"] in external
                )
        for analysis, scope in scopes:
            if scope not in external:
                writer.writerows(_grid_rows(analysis, scope))


def _summary_rows(
    analysis: Mapping[str, Any], scope: str
) -> list[dict[str, Any]]:
    """Flatten candidate winner-region summaries with an explicit
    denominator.
    """
    baseline = {
        row["method"]: row
        for row in (analysis.get("baseline") or {}).get("candidates", [])
    }
    for row in analysis.get("candidate_summary", []):
        if "configured_rank" not in row and row["method"] in baseline:
            row.update(_configured_candidate_summary(baseline[row["method"]]))
    return [
        {
            "scope": scope,
            "baseline_winner": (analysis.get("baseline") or {}).get("winner"),
            "point_count": analysis.get("point_count", 0),
            "scored_point_count": analysis.get("scored_point_count", 0),
            **row,
        }
        for row in analysis.get("candidate_summary", [])
    ]


def _path_rows(paths: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Flatten one-dimensional path scans for a replayable CSV artifact."""
    rows: list[dict[str, Any]] = []
    if not paths:
        return rows
    for item in paths.get("paths", []):
        component = item.get("component")
        for point in item.get("points", []):
            rows.append(
                {
                    "component": component,
                    "configured_weight": item.get("configured_weight"),
                    "resolution": item.get("resolution"),
                    **{
                        key: value
                        for key, value in point.items()
                        if key != "scores"
                    },
                    **{
                        f"score_{method}": value
                        for method, value in point.get("scores", {}).items()
                    },
                }
            )
    return rows


def scored_weight_paths(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Recover short path sweeps for archives predating scores or exact switch
    weights.
    """
    paths = payload.get("one_weight_paths") or {}
    if any(
        "continuous_intervals" not in item
        or any("scores" not in p for p in item["points"])
        for item in paths.get("paths", [])
    ):
        return analyze_weight_paths(
            payload["scorecard"], resolution=paths["resolution"]
        )
    return paths


def full_grid_rank_frequency(
    payload: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Read the saved full-lattice ranks, including pre-frequency exports."""
    analysis = payload.get("analysis") or {}
    if "rank_frequency" in analysis:
        return analysis["rank_frequency"]
    summaries = analysis.get("candidate_summary", [])
    n = analysis.get("scored_point_count", 0)
    counts = Counter()
    if n and analysis.get("points_storage") == "grid_csv":
        source = (payload.get("artifacts") or {}).get("grid")
        if not source or not Path(source).is_file():
            raise FileNotFoundError(
                "The source table is required to recover ranks from the "
                "archived Grid.csv."
            )
        for chunk in pd.read_csv(
            source, usecols=["scope", "method", "rank"], chunksize=100_000
        ):
            ranked = chunk.loc[chunk["scope"].eq("full_simplex")].dropna(
                subset=["rank"]
            )
            counts.update(ranked.groupby(["method", "rank"]).size().to_dict())
    else:
        for point in analysis.get("points", []):
            counts.update(
                (row["method"], row["rank"])
                for row in point["candidates"]
                if row["rank"]
            )
    n_ranks = sum(bool(row["eligible"]) for row in summaries)
    if sum(counts.values()) != n * n_ranks:
        raise ValueError(
            "Archived full-grid ranks disagree with the recorded "
            "scored-point count."
        )
    rows = []
    for candidate in summaries:
        for rank in range(1, n_ranks + 1):
            count = (
                counts[candidate["method"], rank]
                if candidate["eligible"] and n
                else None
            )
            rows.append(
                {
                    "method": candidate["method"],
                    "eligible": candidate["eligible"],
                    "rank": rank,
                    "count": count,
                    "fraction": count / n if count is not None else None,
                    "scored_point_count": n,
                }
            )
    return rows


def _coverage(analysis: Mapping[str, Any] | None, scope: str) -> dict[str, Any]:
    """Return a compact, clearly scoped winner-fraction summary."""
    analysis = analysis or {}
    return {
        "scope": scope,
        "point_count": int(analysis.get("point_count", 0) or 0),
        "scored_point_count": int(analysis.get("scored_point_count", 0) or 0),
        "baseline_winner": (analysis.get("baseline") or {}).get("winner"),
        "baseline_winner_fraction": analysis.get("baseline_winner_fraction"),
        "winner_fractions": {
            row.get("method"): row.get("win_fraction")
            for row in analysis.get("candidate_summary", [])
        },
    }


def _four_component_slice_axis(scorecard: Mapping[str, Any]) -> str | None:
    """Return the shared sample-structure axis for a four-component stage.

    Correction and normalization have different component identifiers, but
    both expose sample-structure preservation.  Sensitivity slices therefore
    use that shared scientific axis rather than an implementation-specific
    OOF component or whichever component happens to be last in the scorecard.
    """
    supported = set(scorecard.get("supported_components", ()))
    for candidate in ("sample_structure", "sample_structure_score"):
        if candidate in supported:
            return candidate
    return None


def _write_outputs(
    payload: dict[str, Any],
    output_dir: str | Path,
    *,
    show_plot: bool = False,
) -> None:
    source_grid = (payload.get("artifacts") or {}).get("grid")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    label = str(payload["stage"]).capitalize()
    stem = f"{label}_Weight_Sensitivity"
    paths = {
        "scorecard": directory / f"{stem}_Scorecard.json",
        "result": directory / f"{stem}.json",
        "grid": directory / f"{stem}_Grid.csv",
        "summary": directory / f"{stem}_Summary.csv",
        "rank_frequency": directory / f"{stem}_Rank_Frequency.csv",
        "dashboard_svg": directory / f"{stem}_Dashboard.svg",
        "dashboard_pdf": directory / f"{stem}_Dashboard.pdf",
        "paths": directory / f"{stem}_Paths.csv",
        "winner_intervals": directory / f"{stem}_Winner_Intervals.csv",
    }
    if payload["status"] == "not_evaluated":
        # The status, reason and any available candidate scores are in the JSON.
        kept = {"result"}
        if payload.get("scorecard") is not None:
            kept.add("scorecard")
            paths["scorecard"].write_text(
                json.dumps(payload["scorecard"], indent=2, allow_nan=False),
                encoding="utf-8",
            )
        payload["artifacts"] = {key: str(paths[key].resolve()) for key in kept}
        paths["result"].write_text(
            json.dumps(_disk_payload(payload), allow_nan=False),
            encoding="utf-8",
        )
        for key, path in paths.items():
            if key not in kept:
                path.unlink(missing_ok=True)
        (directory / f"{stem}_Coverage.csv").unlink(missing_ok=True)
        return
    rank_frequency = full_grid_rank_frequency(payload)
    if payload.get("one_weight_paths"):
        payload["one_weight_paths"] = scored_weight_paths(payload)
    if payload.get("analysis") is not None:
        payload["analysis"]["rank_frequency"] = rank_frequency
    payload["artifacts"] = {
        name: str(path.resolve()) for name, path in paths.items()
    }
    paths["scorecard"].write_text(
        json.dumps(
            payload.get("scorecard"),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    analysis = payload.get("analysis") or {}
    slices = payload.get("slices", [])
    summaries = [
        dict(
            row,
            is_configured_slice=not slices
            and len(analysis.get("supported_components", [])) < 4,
        )
        for row in _summary_rows(analysis, "full_simplex")
    ]
    for item in slices:
        summaries.extend(
            dict(row, is_configured_slice=item["contains_baseline"])
            for row in _summary_rows(item["analysis"], item["name"])
        )
    grid_columns = (
        ["scope", "point_id", "profile"]
        + [
            f"weight_{name}"
            for name in (payload.get("scorecard") or {}).get("components", [])
        ]
        + [
            "winner",
            "margin",
            "method",
            "eligible",
            "score",
            "rank",
            "selected",
        ]
    )
    summary_columns = [
        "scope",
        "is_configured_slice",
        "baseline_winner",
        "point_count",
        "scored_point_count",
        "method",
        "eligible",
        "configured_score",
        "configured_rank",
        "ineligibility_reason",
        "wins",
        "win_fraction",
        "best_rank",
        "worst_rank",
        "min_score",
        "max_score",
    ]
    _write_grid_csv(payload, paths["grid"], grid_columns, source_grid)
    pd.DataFrame(summaries, columns=summary_columns).to_csv(
        paths["summary"], index=False
    )
    pd.DataFrame(
        rank_frequency,
        columns=[
            "method",
            "eligible",
            "rank",
            "count",
            "fraction",
            "scored_point_count",
        ],
    ).to_csv(paths["rank_frequency"], index=False)
    (directory / f"{stem}_Coverage.csv").unlink(missing_ok=True)
    pd.DataFrame(
        _path_rows(payload.get("one_weight_paths")),
        columns=[
            "component",
            "configured_weight",
            "resolution",
            "weight",
            "winner",
            "margin",
            "scored_point",
            *[
                f"score_{row['method']}"
                for row in analysis.get("candidate_summary", [])
                if row["eligible"]
            ],
        ],
    ).to_csv(paths["paths"], index=False)
    intervals = [
        {"component": item["component"], **interval}
        for item in (payload.get("one_weight_paths") or {}).get("paths", [])
        for interval in item.get("continuous_intervals", [])
    ]
    pd.DataFrame(
        intervals, columns=["component", "winner", "start", "end"]
    ).to_csv(paths["winner_intervals"], index=False)

    from ..plotting.sensitivity import plot_weight_sensitivity_dashboard
    from ..plotting.base import BasePlotter

    dashboard = plot_weight_sensitivity_dashboard(payload)
    BasePlotter().save_and_show_pw(
        dashboard,
        file_path=str(paths["dashboard_svg"]),
        show_plot=False,
        save_format=["svg", "pdf"],
    )
    if show_plot:
        BasePlotter.preview_saved_dashboard(paths["dashboard_svg"])
    _externalize_grid_points(payload)
    # Streaming JSON avoids constructing a second large serialized string;
    # analysis aliases are persisted as paths instead of duplicate point lists.
    with paths["result"].open("w", encoding="utf-8") as handle:
        json.dump(
            _disk_payload(payload),
            handle,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )


def export_weight_sensitivity(
    scorecard: Mapping[str, Any],
    output_dir: str | Path | None = None,
    *,
    step: float | None = None,
    resolution: int | None = None,
    show_plot: bool = False,
) -> dict[str, Any]:
    """Analyze one saved scorecard and optionally export tables and dashboard.

    ``output_dir`` is the directory receiving the files (no implicit subfolder).
    User-supplied stage weights already stored in the scorecard are the
    baseline.
    Two supported components produce a one-dimensional weight interval. Three
    supported components produce a ternary grid. Four also produce three
    ternary slices, holding sample-structure preservation at 0, its baseline
    weight, and
    0.5 (duplicate slices are removed). Unsupported axes are excluded.
    Each stage writes one unified SVG/PDF dashboard. ``show_plot`` also emits
    its PNG preview through the same exporter used by the other dashboards.
    ``step`` sets the full-simplex spacing and the one-weight path's x spacing.
    Slice spacing is the same fraction of the remaining free weight mass.
    The default step is 0.01. Existing direct API callers may instead supply
    ``resolution``; explicitly supplying inconsistent settings is an error.
    """
    intervals = resolve_weight_resolution(step=step, resolution=resolution)
    # A strict JSON copy guarantees that exports never mutate the live audit.
    card = json.loads(json.dumps(scorecard, allow_nan=False))
    baseline = reweight_scorecard(card)
    supported = card["supported_components"]
    eligible_count = sum(
        candidate["eligible"] for candidate in card["candidates"]
    )
    reason = None
    if not supported:
        reason = "no_input_supported_components"
    elif eligible_count < 2:
        reason = "fewer_than_two_eligible_candidates"
    elif len(supported) < 2:
        reason = "fewer_than_two_supported_components"
    analysis = (
        _empty_analysis(card)
        if reason
        else analyze_weight_sensitivity(card, resolution=intervals)
    )
    payload = {
        "schema_version": 1,
        "stage": card["stage"],
        "status": "not_evaluated" if reason else "evaluated",
        "reason": reason,
        "step": 1.0 / intervals,
        "resolution": intervals,
        "grid_step_interpretation": (
            "Absolute weight step on the full simplex and each one-weight x "
            "axis; "
            "slice free weights use this fraction of the remaining mass"
        ),
        "evaluation": "Frozen component scores; no algorithm or mask refit",
        "frequency_interpretation": (
            "Fraction of the declared deterministic grid; not a probability "
            "or confidence interval"
        ),
        "scorecard": card,
        "analysis": analysis,
        "full_simplex": analysis,
        "slices": [],
        "configured_slice": None,
        "one_weight_paths": analyze_weight_paths(card, resolution=intervals + 1)
        if reason is None
        else {
            "schema_version": 1,
            "stage": card["stage"],
            "profile": card["profile"],
            "components": card["components"],
            "supported_components": card["supported_components"],
            "baseline": baseline,
            "resolution": 0,
            "paths": [],
        },
        "coverage": {},
        "dashboard_layout": "not_evaluated"
        if reason
        else (
            "four_component_slices"
            if len(supported) == 4
            else "three_component_ternary"
            if len(supported) == 3
            else "two_component_weight_line"
        ),
        "artifacts": {},
    }
    if reason is None and len(supported) == 4:
        fixed_component = _four_component_slice_axis(card)
        if fixed_component is None:
            # Retain a valid full grid and make the missing common axis
            # explicit rather than silently fixing an arbitrary component.
            payload["dashboard_layout"] = (
                "four_component_no_sample_structure_axis"
            )
        else:
            default = baseline["effective_weights"][fixed_component]
            seen = []
            for value in (0.0, default, 0.5):
                if any(
                    np.isclose(value, old, rtol=0, atol=1e-12) for old in seen
                ):
                    continue
                seen.append(value)
                is_baseline = bool(
                    np.isclose(value, default, rtol=0, atol=1e-12)
                )
                payload["slices"].append(
                    {
                        "name": f"{fixed_component}={value:.8g}",
                        "fixed_component": fixed_component,
                        "fixed_value": value,
                        "free_weight_step": (1.0 - value) / intervals,
                        "contains_baseline": is_baseline,
                        "analysis": analyze_weight_sensitivity(
                            card,
                            resolution=intervals,
                            fixed_weights={fixed_component: value},
                        ),
                    }
                )
    if reason is None:
        if len(supported) == 4:
            configured = next(
                (
                    item
                    for item in payload["slices"]
                    if item["contains_baseline"]
                ),
                payload["slices"][0] if payload["slices"] else None,
            )
            payload["configured_slice"] = (
                configured["analysis"] if configured else None
            )
        else:
            payload["configured_slice"] = analysis
        payload["coverage"] = {
            "configured_slice": _coverage(
                payload["configured_slice"], "configured_slice"
            ),
            "full_simplex": _coverage(analysis, "full_simplex"),
            "slices": [
                _coverage(item["analysis"], item["name"])
                for item in payload["slices"]
            ],
        }
    if output_dir is not None:
        _write_outputs(payload, output_dir, show_plot=show_plot)
    return payload


def run_stage_weight_sensitivity(
    result: Any,
    *,
    stage: str,
    config: Mapping[str, Any],
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Shared stage hook; report unavailable AUTO evidence without
    inventing it.
    """
    audit = result.audit
    selection = getattr(audit, "selection", None)
    if not isinstance(selection, Mapping):
        selection = audit.metrics.get("selection", {})
    card = (
        selection.get("scorecard") if isinstance(selection, Mapping) else None
    )
    if isinstance(selection, Mapping) and selection.get("is_auto") is False:
        card = None
    directory = (
        Path(output_dir) / "Weight_Sensitivity"
        if output_dir is not None
        else None
    )
    # New configurations have one explicit step. Honor an explicit interval
    # count only for direct callers still supplying the older field.
    precision = (
        {"resolution": config["resolution"]}
        if "resolution" in config and "step" not in config
        else {"step": config.get("step", 0.01)}
    )
    if card is not None and card.get("stage") != stage:
        raise ValueError("Scorecard stage does not match the stage runner.")
    intervals = resolve_weight_resolution(**precision)
    previous = getattr(result, "weight_sensitivity", None)
    if (
        previous is not None
        and previous.get("stage") == stage
        and previous.get("resolution") == intervals
        and previous.get("scorecard") == card
    ):
        if directory is None:
            return previous
        artifacts = previous.get("artifacts") or {}
        if (
            "coverage" not in artifacts
            and artifacts.get("dashboard_svg")
            and all(
                Path(path).is_file()
                and Path(path).parent == directory.resolve()
                for path in artifacts.values()
            )
        ):
            from ..plotting.base import BasePlotter

            BasePlotter.preview_saved_dashboard(artifacts["dashboard_svg"])
            return previous
        # Rebuild from the scorecard when an externalized grid was moved or
        # deleted. All other exports can use the existing numerical analysis.
        grid = artifacts.get("grid")
        if not grid or Path(grid).is_file():
            _write_outputs(previous, directory, show_plot=True)
            return previous
    if card is not None:
        return export_weight_sensitivity(
            card,
            directory,
            **precision,
            show_plot=directory is not None,
        )
    payload = {
        "schema_version": 1,
        "stage": stage,
        "status": "not_evaluated",
        "reason": "no_auto_scorecard",
        "step": 1.0 / intervals,
        "resolution": intervals,
        "evaluation": "No frozen AUTO scorecard; no methods were refitted",
        "frequency_interpretation": "No weight grid was evaluated",
        "scorecard": None,
        "analysis": None,
        "full_simplex": None,
        "slices": [],
        "artifacts": {},
        "configured_slice": None,
        "one_weight_paths": None,
        "coverage": {},
        "dashboard_layout": "not_evaluated",
    }
    if directory is not None:
        _write_outputs(payload, directory, show_plot=True)
    return payload


__all__ = ["export_weight_sensitivity", "run_stage_weight_sensitivity"]
