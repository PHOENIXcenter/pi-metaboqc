"""Load, validate, and normalize pipeline configuration files.

This module owns the format-specific JSON and TOML readers and converts their
contents into the shared Pydantic pipeline schema. Keeping configuration I/O
separate prevents unrelated filesystem helpers from becoming a grab-bag API.
"""

import json
from pathlib import Path, PureWindowsPath
from typing import Any

from loguru import logger
from pydantic import ValidationError

from ..config.schema import (
    PipelineConfig,
    normalize_imputation_route_options,
    normalize_spline_options,
)


def _load_json(path: Path) -> dict[str, Any]:
    """Return raw configuration data from a JSON file."""
    with path.open(mode="r", encoding="utf-8-sig") as stream:
        return json.load(stream)


def _load_toml(path: Path) -> dict[str, Any]:
    """Return raw configuration data from a TOML file."""
    try:
        import tomllib
    except ImportError:
        try:
            import tomli as tomllib
        except ImportError as exc:
            raise ImportError(
                "TOML support on Python < 3.11 requires the 'tomli' package."
            ) from exc

    return tomllib.loads(path.read_text(encoding="utf-8-sig"))


def _read_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file does not exist: {path}")

    loaders = {".json": _load_json, ".toml": _load_toml}
    # Resolve the parser strictly from the suffix so unsupported formats never
    # reach schema validation with misleading field errors.
    try:
        loader = loaders[path.suffix.lower()]
    except KeyError as exc:
        message = (
            f"Unsupported config format: {path.suffix.lower()}. "
            "Use JSON or TOML."
        )
        logger.error(message)
        raise ValueError(message) from exc

    values = loader(path)
    if not isinstance(values, dict):
        raise ValueError(f"Expected a configuration mapping in {path}.")
    return values


def _read_config_layers(
    config_path: str | Path,
    use_advanced: bool,
    advanced_config: str | Path | None,
) -> list[tuple[Path, dict[str, Any]]]:
    path = Path(config_path).resolve()
    primary = _read_config(path)
    layers = [(path, primary)]
    explicit_path = advanced_config is not None and advanced_config != "auto"
    if explicit_path and not use_advanced:
        raise ValueError(
            "An explicit advanced_config path conflicts with "
            "use_advanced=False."
        )
    if path.suffix.lower() != ".toml":
        if explicit_path:
            raise ValueError(
                "An advanced_config path requires a TOML base configuration."
            )
        return layers

    declared = primary.pop("advanced_config", None)
    if not use_advanced or advanced_config is None:
        return layers
    if explicit_path:
        reference = advanced_config
        if not isinstance(reference, (str, Path)) or not str(reference).strip():
            raise ValueError(
                "advanced_config must be 'auto', None, or a TOML path."
            )
    else:
        reference = declared
        if reference is None:
            return layers
        if (
            not isinstance(reference, str)
            or not reference.strip()
            or Path(reference).anchor
            or PureWindowsPath(reference).anchor
        ):
            raise ValueError(
                f"advanced_config in {path} must be a relative TOML path."
            )
    companion = (path.parent / reference).resolve()
    if companion.suffix.lower() != ".toml" or companion == path:
        raise ValueError(
            f"advanced_config in {path} must identify a separate TOML file."
        )
    advanced = _read_config(companion)
    if "advanced_config" in advanced:
        raise ValueError(
            "An advanced configuration cannot declare advanced_config: "
            f"{companion}"
        )
    layers.append((companion, advanced))
    return layers


def pipeline_config_paths(
    config_path: str | Path,
    *,
    use_advanced: bool = True,
    advanced_config: str | Path | None = "auto",
) -> tuple[Path, ...]:
    """Return the actual configuration inputs in primary, companion order."""
    layers = _read_config_layers(config_path, use_advanced, advanced_config)
    return tuple(path for path, _ in layers)


def load_pipeline_config(
    config_path: str | Path,
    *,
    use_advanced: bool = True,
    advanced_config: str | Path | None = "auto",
) -> dict[str, Any]:
    """Load a standalone configuration or a primary TOML and its named
    companion.

    For TOML, "auto" follows the primary file's companion declaration. Pass
    a path to choose another companion (relative to the primary file or
    absolute), or None to load only the primary file and use package defaults
    for omitted fields. Existing callers may also use use_advanced=False.
    """
    layers = _read_config_layers(config_path, use_advanced, advanced_config)
    path, primary = layers[0]
    if len(layers) == 2:
        companion, advanced = layers[1]
        normalizers = {
            "MissingValueImputer": normalize_imputation_route_options,
            "SignalCorrector": normalize_spline_options,
        }
        for section, extra in advanced.items():
            if section not in primary:
                primary[section] = extra
                continue
            base = primary[section]
            if not isinstance(base, dict) or not isinstance(extra, dict):
                raise ValueError(
                    f"Expected a table for {section} in {path} and {companion}."
                )
            normalize = normalizers.get(section, dict)
            base, extra = normalize(base), normalize(extra)
            overlap = sorted(base.keys() & extra.keys())
            if overlap:
                fields = ", ".join(f"{section}.{name}" for name in overlap)
                raise ValueError(
                    f"Settings declared in both {path} and {companion}: "
                    f"{fields}"
                )
            primary[section] = {**base, **extra}

    correction = primary.get("SignalCorrector")
    if isinstance(correction, dict) and "rlsc_robust" in correction:
        raise ValueError(
            "SignalCorrector.rlsc_robust was removed in 1.6. Remove it and "
            "choose base_est explicitly: Auto for candidate selection, "
            "QC-RLSC for ordinary smoothing or MetaNorm-rLOESS for robust "
            "smoothing. These choices do not reproduce a 1.5 fit."
        )

    sources = ", ".join(str(file) for file, _ in layers)
    try:
        validated = PipelineConfig.model_validate(primary)
    except ValidationError as exc:
        logger.error(
            f"Pipeline configuration validation failed in {sources}:\n{exc}"
        )
        raise ValueError(
            "Configuration File Error. See logs for details."
        ) from exc

    logger.success("Pipeline configuration loaded from {}.", sources)
    return validated.model_dump()
