"""Render the parameter reference from the local schema and demo settings.

Run from a checkout with the project dependencies installed. Use --check in
CI to detect changes in defaults, constraints, help text or tutorial settings.
"""

import argparse
import json
from pathlib import Path
import sys

try:
    import tomllib
except ImportError:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "src" / "pimqc" / "resources" / "demo"
TARGET = ROOT / "docs" / "parameter_reference.md"
PREFERRED = {"mar_method": "r_route_method", "mnar_method": "s_route_method"}

# Start a short section at each change of task in the model declaration.
GROUPS = {
    "Dataset": {
        "mode": "Acquisition and metadata",
        "internal_standard": "References and injection order",
    },
    "QualityAssessor": {"export_individual_panels": "Diagnostics"},
    "FeatureFilter": {
        "sample_mv_tol": "Coverage and batch absence",
        "mnar_group_mv_tol": "Rescue rules and distribution tests",
        "blank_qc_ratio_tol": "Quality after correction",
    },
    "SignalCorrector": {
        "implementation": "Correction candidates and weights",
        "loess_span": "Ordinary QC-RLSC",
        "rloess_span_selection": "MetaNorm-rLOESS",
        "spline_scope": "Cubic spline correction",
        "rf_n_tree": "QC-RFSC",
        "serrf_n_tree": "SERRF",
        "svr_kernel": "QC-SVR",
        "ruv_k": "RUV controls",
        "waveica_components": "WaveICA",
        "regression_backend": "Training support and validation",
    },
    "MissingValueImputer": {
        "imputation_policy": "Cell routing and delivery",
        "implementation": "Imputation methods and weights",
        "knn_neighbors": "Reconstruction settings",
        "sim_mask_ratio": "Masking and sensitivity",
    },
    "DataNormalizer": {"qc_pool_column": "Normalization and QC materials"},
    "WeightSensitivity": {"enabled": "Reweighting saved scores"},
}

NOTES = {
    "Dataset": (
        "Replace the tutorial feature lists and role labels with entries "
        "from [your own data](input_data.md). A sample ID identifies one "
        "injection, even when the same subject was measured repeatedly."
    ),
    "QualityAssessor": (
        "The numeric type matters. With four usable reference features, "
        "`1` means one flagged feature, `1.0` means four, and `0.5` means "
        "two. Review diagnostic flags before deciding to exclude samples."
    ),
    "FeatureFilter": (
        "Use fractions for missingness and precision. For example, `0.30` "
        "means 30%. Rescue rules can overlap and historical `mnar_*` "
        "names describe processing decisions. A rescue alone does not "
        "establish a missingness mechanism. See the "
        "[diagnostic reference fields](#missingnessdiagnosticreference)."
    ),
    "SignalCorrector": (
        "Full fits use all eligible training QCs. Out-of-fold (OOF) "
        "evaluation scores QCs withheld from each fit. Check each batch "
        "and feature separately. With an omitted full-fit minimum, the "
        "schema checks the OOF and distinct-order limits against four "
        "training QCs before the runtime sparse-QC rule is applied. "
        "R adapters require the standard QC-SVR, QC-RFSC and SERRF "
        "method minima of four and the SERRF split minimum of five. "
        "See [provider restrictions](r_backend.md)."
    ),
    "MissingValueImputer": (
        "Use `r_route_method` and `s_route_method` in new configurations. "
        "Validated dictionaries retain `mar_method` and `mnar_method`, "
        "respectively. Supply only one name per setting. "
        "The `joint_tests` policy enables joint testing in FeatureFilter. "
        "Turning on the tests in FeatureFilter alone leaves the imputation "
        "policy unchanged. See [censoring evidence](#censoringevidence)."
    ),
    "DataNormalizer": (
        "The scoring reference and the eligible candidate pool can "
        "differ. Check the stated output scale before downstream analysis."
    ),
    "WeightSensitivity": (
        "The grid changes weights on existing scores. Repeated masking "
        "is controlled separately in [MissingValueImputer]"
        "(#missingvalueimputer)."
    ),
}


def _read_toml(path):
    return tomllib.loads(path.read_text(encoding="utf-8-sig"))


def _value(value):
    """Keep JSON types distinct and allow line breaks in long lists."""
    if isinstance(value, list) and value:
        return "[" + ", ".join(map(_value, value)) + "]"
    if isinstance(value, dict) and value:
        return (
            "{"
            + ", ".join(f"{_value(k)} = {_value(v)}" for k, v in value.items())
            + "}"
        )
    return "`" + json.dumps(value, ensure_ascii=False).replace("|", r"\|") + "`"


def _type(field):
    """Describe the JSON schema without relying on Python typing repr."""
    if "anyOf" in field:
        return " or ".join(map(_type, field["anyOf"]))
    if "enum" in field:
        return ", ".join(map(_value, field["enum"]))
    if "const" in field:
        return _value(field["const"])
    if "$ref" in field:
        return field["$ref"].split("/")[-1]
    kind = field["type"]
    if kind == "array":
        if "prefixItems" in field:
            return "pair of " + _type(field["prefixItems"][0]) + "s"
        if field.get("minItems") == field.get("maxItems") == 2:
            return "pair of " + _type(field["items"]) + "s"
        length = "nonempty " if field.get("minItems") else ""
        return length + "list of (" + _type(field["items"]) + ")"
    if kind == "object":
        return "table of " + _type(field["additionalProperties"]) + " values"
    if kind == "null":
        return "`null`"
    if field.get("minLength"):
        kind = "nonempty " + kind
    limits = []
    for key, symbol in (
        ("minimum", "≥"),
        ("exclusiveMinimum", ">"),
        ("maximum", "≤"),
        ("exclusiveMaximum", "<"),
    ):
        if key in field:
            limits.append(f"{symbol} {field[key]}")
    return kind + (" " + " and ".join(limits) if limits else "")


def _header(version, count, sources):
    links = " · ".join(f"[{name}](#{name.lower()})" for name in GROUPS)
    total = sum(sources.values())
    base = "../src/pimqc/resources/demo/pipeline_parameters"
    return f"""# π-MetaboQC {version} parameter reference

Find a setting by section or search for its exact name. For study-specific
choices, start with [parameter selection](parameter_selection.md). For file
loading and overrides, see [configuration](configuration.md).

{links}

This page covers {total} settings in {len(GROUPS)} sections.
The [primary TOML]({base}.toml) sets {sources["primary"]} and the
[advanced TOML]({base}.advanced.toml) sets {sources["advanced"]}.
The remaining {sources["model"]} come from model defaults or linked
validation rules.
Nested records and the loader directive `advanced_config` do not count as
separate settings. The tutorial differs from the model in **{count} values**,
including explicit candidate lists. Some changes leave the fit unchanged.

**How to read each row.** Default means the value in `PipelineConfig()`.
Tutorial means the validated value after both TOMLs load, before data-dependent
choices and runtime overrides. The word in parentheses identifies its source.
Omit a key in TOML to accept its default. JSON `null` and the string `"None"`
have different meanings. Use the exact listed spelling inside arrays.
Numbers may be integers or decimals unless an integer is specified.

**Shared constraints.** Use distinct entries in candidate, sensitivity and
stage lists. For score tables, supply all the named ratios shown in the default.
Use finite nonnegative numbers with at least one positive value. See
[AUTO selection](auto_selection.md) for how the stage handles missing evidence.
The schema checks types and bounds. The notes below also cover conditions
checked at fit time and interactions between settings.
"""


def render():
    """Return the reference for the checkout that contains this script."""
    sys.path.insert(0, str(ROOT / "src"))
    from pimqc.config import PipelineConfig
    from pimqc.io import load_pipeline_config

    primary = DEMO / "pipeline_parameters.toml"
    base = _read_toml(primary)
    extra = _read_toml(DEMO / base["advanced_config"])
    demo = load_pipeline_config(primary)
    defaults = PipelineConfig().model_dump(mode="json")
    demo = PipelineConfig.model_validate(demo).model_dump(mode="json")
    if defaults.keys() != GROUPS.keys():
        raise ValueError("Update the stage groups to match PipelineConfig.")
    definitions = PipelineConfig.model_json_schema()["$defs"]
    counts = {"primary": 0, "advanced": 0, "model": 0}
    changed = 0
    body = []
    for stage, groups in GROUPS.items():
        body += [f"## {stage}", NOTES[stage]]
        model = PipelineConfig.model_fields[stage].annotation
        fields = definitions[model.__name__]["properties"]
        if (
            not groups.keys() <= fields.keys()
            or next(iter(fields)) not in groups
        ):
            raise ValueError(f"Update the group headings for {stage}.")
        for name, field in fields.items():
            if name in groups:
                body += [
                    f"### {groups[name]}",
                    "| Setting and values | Default, tutorial and use |"
                    "\n| --- | --- |",
                ]
            key = PREFERRED.get(name, name)
            source = "model"
            for label, layer in (("primary", base), ("advanced", extra)):
                if {key, name}.intersection(layer.get(stage, {})):
                    source = label
            counts[source] += 1
            default, example = defaults[stage][name], demo[stage][name]
            changed += int(default != example)
            tutorial = (
                f"**Tutorial** ({source}) {_value(example)}"
                if default != example
                else f"Tutorial ({source}) same"
            )
            spec = _type(field)
            if name == "n_jobs":
                spec = "integer (-1 or ≥ 1)"
            if name in {"is_outlier_threshold", "orf_outlier_threshold"}:
                spec = "fraction from 0.0 to 1.0 or integer ≥ 1"
            if name in {"regression_batch_size", "serrf_batch_size"}:
                spec += " ≥ 1"
            if any(
                getattr(m, "strict", False)
                for m in model.model_fields[name].metadata
            ):
                spec += " (strict type for supplied values)"
            body[-1] += (
                f"\n| `{key}`<br>{spec} | Default {_value(default)}"
                f"<br>{tutorial}<br>{field['description']} |"
            )
    body.append("## Nested records")
    for name in ("MissingnessDiagnosticReference", "CensoringEvidence"):
        schema = definitions[name]
        body += [
            f"### {name}",
            "| Key | Values | Default | Use |\n| --- | --- | --- | --- |",
        ]
        for key, field in schema["properties"].items():
            default = (
                "required"
                if key in schema["required"]
                else _value(field["default"])
            )
            body[-1] += (
                f"\n| `{key}` | {_type(field)} | {default} "
                f"| {field['description']} |"
            )
    version = _read_toml(ROOT / "pyproject.toml")["project"]["version"]
    body.insert(0, _header(version, changed, counts).rstrip())
    body.append(
        "Generated from the [configuration models]"
        "(../src/pimqc/config/schema.py) and demo files. "
        "After editing either, run "
        "`python tools/generate_parameter_reference.py` from the repository "
        "root. Add `--check` to verify the checked-in copy."
    )
    return "\n\n".join(body) + "\n"


def main():
    """Update the Markdown or exit unsuccessfully when it is out of date."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = render()
    if args.check:
        if not TARGET.exists() or TARGET.read_text(encoding="utf8") != text:
            raise SystemExit(
                "Regenerate docs/parameter_reference.md with "
                "python tools/generate_parameter_reference.py"
            )
    else:
        TARGET.write_text(text, encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
