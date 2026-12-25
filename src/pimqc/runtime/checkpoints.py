"""Atomic, process-local pipeline checkpoints for explicitly requested
resumption.

Checkpoint pickle files are private trusted local state. Scientific exports keep
using the ordinary stage lifecycle and output directories.
"""

from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import os
from pathlib import Path
import pickle
import tempfile
from dataclasses import fields, is_dataclass

import numpy as np
import pandas as pd

from loguru import logger

_ACTIVE = ContextVar("pimqc_stage_checkpoints", default=None)


def _frame_values(frame):
    if not len(frame.columns):
        return b""
    try:
        return pd.util.hash_pandas_object(frame, index=False).values.tobytes()
    except TypeError:
        return tuple(_digest(series.tolist()) for _, series in frame.items())


def _digest(value):
    """Hash semantic values without pandas' mutable internal caches."""
    if isinstance(value, pd.DataFrame):
        parts = (
            "frame",
            _digest(value.index),
            _digest(value.columns),
            tuple(map(str, value.dtypes)),
            _frame_values(value),
            _digest(value.attrs),
        )
    elif isinstance(value, (pd.Series, pd.Index)):
        parts = (
            type(value).__name__,
            tuple(value.names) if isinstance(value, pd.Index) else value.name,
            str(value.dtype)
            if not isinstance(value, pd.MultiIndex)
            else tuple(map(str, value.dtypes)),
            pd.util.hash_pandas_object(value, index=False).values.tobytes(),
            _digest(value.index) if isinstance(value, pd.Series) else None,
        )
    elif isinstance(value, dict):
        parts = (
            "mapping",
            tuple(
                sorted(
                    (_digest(key), _digest(item)) for key, item in value.items()
                )
            ),
        )
    elif isinstance(value, (list, tuple)):
        parts = (type(value).__name__, tuple(_digest(item) for item in value))
    elif isinstance(value, (set, frozenset)):
        parts = (
            type(value).__name__,
            tuple(sorted(_digest(item) for item in value)),
        )
    elif isinstance(value, np.ndarray):
        parts = (
            "array",
            str(value.dtype),
            value.shape,
            _digest(value.tolist())
            if value.dtype.hasobject
            else value.tobytes(),
        )
    elif is_dataclass(value) and not isinstance(value, type):
        parts = (
            type(value).__qualname__,
            tuple(
                (field.name, _digest(getattr(value, field.name)))
                for field in fields(value)
            ),
        )
    else:
        parts = value
    return hashlib.sha256(pickle.dumps(parts, protocol=5)).hexdigest()


def _dataset_identity(data):
    """Hash every matrix, annotation, schema and processing-context field."""
    return _digest(
        (
            data.intensity,
            data.sample_metadata,
            data.feature_metadata,
            data.schema,
            data.context,
        )
    )


def stage_source_identity(section, *, presentation=False):
    """Identify numerical code separately from export and rendering code."""
    root = Path(__file__).resolve().parents[1]
    own = {
        "SignalCorrector": "correction",
        "MissingValueImputer": "imputation",
        "DataNormalizer": "normalization",
        "QualityAssessor": "assessment",
        "FeatureFilter": "filtering",
        "MetaboDatasetBuilder": "dataset",
    }.get(section)
    sources = {}
    for source in sorted(root.rglob("*")):
        if source.suffix.lower() not in {".py", ".r", ".j2"}:
            continue
        parts = source.relative_to(root).parts
        if "resources" in parts:
            continue
        if not presentation and parts[0] in {
            "plotting",
            "reporting",
            "templates",
        }:
            continue
        if (
            own is not None
            and len(parts) > 2
            and parts[0] in {"processing", "plotting"}
        ):
            if (
                parts[1]
                in {
                    "correction",
                    "imputation",
                    "normalization",
                    "assessment",
                    "filtering",
                }
                and parts[1] != own
            ):
                continue
        sources[source.relative_to(root).as_posix()] = hashlib.sha256(
            source.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
    return sources


def _files(folder):
    return {
        p.relative_to(folder).as_posix(): hashlib.sha256(
            p.read_bytes()
        ).hexdigest()
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def _atomic_pickle(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            pickle.dump(value, stream, protocol=5)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class StageCheckpoints:
    """Validate each stage independently and save calculation before
    rendering.
    """

    def __init__(self, directory, output_dir, resume=True):
        """Resolve checkpoint and output roots and set the resume policy."""
        self.directory = Path(directory).resolve()
        self.output_dir = (
            Path(output_dir).resolve() if output_dir is not None else None
        )
        self.resume = resume

    def identity(self, runner):
        """Identify a stage by its inputs, computation and settings."""
        engine = getattr(runner.processor, "_engine", runner.processor)
        section = type(engine).__name__
        data = getattr(engine, "dataset", None)
        if data is None:
            inputs = _digest(
                (engine.metadata_dataframe, engine.intensity_dataframe)
            )
            config = engine.params
        else:
            inputs = _dataset_identity(data)
            config = engine.config
        options = {
            name: getattr(runner, name)
            for name in (
                "idx_mar",
                "idx_mnar",
                "missingness_tracking",
                "legend_mode",
            )
            if hasattr(runner, name)
        }
        for name in ("sample_result", "missingness_metadata"):
            if hasattr(runner.processor, name):
                options[name] = getattr(runner.processor, name)
        return {
            "schema": 1,
            "runner": type(runner).__name__,
            "input": inputs,
            "parameters": _digest(config),
            "options": _digest(options),
            "sources": stage_source_identity(section),
        }

    def location(self, runner, identity):
        """Locate a checkpoint within the stage-specific directory."""
        label = type(runner).__name__
        if runner.output_dir is not None:
            output = runner.output_dir.resolve()
            if self.output_dir is None or not output.is_relative_to(
                self.output_dir
            ):
                raise ValueError(
                    "Checkpoint stage output is outside the pipeline output "
                    "root."
                )
            label += (
                "_"
                + hashlib.sha256(
                    str(output.relative_to(self.output_dir)).encode()
                ).hexdigest()[:16]
            )
        else:
            label += "_" + identity["input"][:16]
        return self.directory / (label + ".pkl")

    def compute(self, runner):
        """Reuse a valid checkpoint or compute and store the stage result."""
        identity = self.identity(runner)
        path = self.location(runner, identity)
        saved = None
        if self.resume and path.is_file():
            try:
                with path.open("rb") as stream:
                    candidate = pickle.load(stream)
                # Older checkpoints also hashed presentation dependencies. Their
                # numerical subset can be checked without running the fit again.
                previous = dict(candidate["identity"])
                previous["sources"] = {
                    key: value
                    for key, value in previous["sources"].items()
                    if key.split("/")[0]
                    not in {"plotting", "reporting", "templates"}
                }
                if previous == identity:
                    saved = candidate
                    saved["identity"] = identity
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
                ImportError,
                EOFError,
                pickle.UnpicklingError,
            ):
                logger.warning(
                    "Unreadable stage checkpoint {}. Recomputing the stage.",
                    path,
                )
        if saved is None:
            result = runner.compute()
            engine = getattr(runner.processor, "_engine", runner.processor)
            saved = {
                "identity": identity,
                "result": result,
                "state": {
                    key: getattr(engine, key)
                    for key in (
                        "config",
                        "stats",
                        "_cell_routing",
                        "_mask_summary",
                    )
                    if hasattr(engine, key)
                },
                "files": None,
            }
            _atomic_pickle(path, saved)
        else:
            logger.info(
                "Resuming completed calculation for {}.", type(runner).__name__
            )
            engine = getattr(runner.processor, "_engine", runner.processor)
            for key, value in saved["state"].items():
                setattr(engine, key, value)
        presentation = stage_source_identity(
            type(
                getattr(runner.processor, "_engine", runner.processor)
            ).__name__,
            presentation=True,
        )
        published = (
            runner.output_dir is not None
            and saved["files"] is not None
            and saved.get("presentation") == presentation
            and _files(runner.output_dir) == saved["files"]
        )
        return saved["result"], published, (path, saved)

    def published(self, runner, state):
        """Record published files and the presentation code identity."""
        path, saved = state
        saved["files"] = (
            _files(runner.output_dir) if runner.output_dir is not None else {}
        )
        saved["presentation"] = stage_source_identity(
            type(
                getattr(runner.processor, "_engine", runner.processor)
            ).__name__,
            presentation=True,
        )
        _atomic_pickle(path, saved)


@contextmanager
def pipeline_checkpoints(directory=None, output_dir=None, resume=True):
    """Enable trusted local stage reuse only for this pipeline invocation."""
    checkpoints = (
        StageCheckpoints(directory, output_dir, resume)
        if directory is not None
        else None
    )
    with _writer(checkpoints):
        token = _ACTIVE.set(checkpoints)
        try:
            yield
        finally:
            _ACTIVE.reset(token)


@contextmanager
def _writer(checkpoints):
    if checkpoints is None:
        yield
        return
    checkpoints.directory.mkdir(parents=True, exist_ok=True)
    with (checkpoints.directory / "writer.lock").open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt

                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(
                f"Checkpoint directory already in use: {checkpoints.directory}"
            ) from error
        yield


def active_checkpoints():
    """Return the checkpoint manager for the current execution context."""
    return _ACTIVE.get()
