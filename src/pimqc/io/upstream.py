"""Read aligned, single-assay quantitative text exports from upstream tools."""

from __future__ import annotations

import csv
import os
import re
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..core.dataset import MetaboDataset, SampleRoleLabels


_MISSING = ("", "NA", "N/A")
_FIELDS = ("Sample Name", "Sample Type", "Batch", "Inject Order")
_MSDIAL_FIELDS = {
    "Class": "MS-DIAL Class",
    "Type": "Sample Type",
    "Injection order": "Inject Order",
    "Batch ID": "Batch",
}
_XCMS_ANNOTATIONS = {
    "mzmed",
    "mzmin",
    "mzmax",
    "rtmed",
    "rtmin",
    "rtmax",
    "npeaks",
    "sample",
}


@dataclass
class UpstreamFeatureTable:
    """Feature-by-injection intensities and the corresponding acquisition
    manifest.
    """

    project_intensity: pd.DataFrame
    project_meta: pd.DataFrame

    def to_dataset(self, pipeline_params: dict | None = None) -> MetaboDataset:
        """Build the native object after verifying complete acquisition
        metadata.
        """
        # The builder also imports pimqc.io for stage output.
        from ..dataset.builder import build_dataset

        settings = (pipeline_params or {}).get("Dataset", {})
        roles = SampleRoleLabels.from_mapping(settings.get("sample_dict", {}))
        meta = self.project_meta.copy()
        for field in _FIELDS:
            if (
                field not in meta
                or meta[field].isna().any()
                or meta[field].astype(str).str.strip().eq("").any()
            ):
                raise ValueError(
                    "Complete the acquisition manifest before building a "
                    f"dataset: {field}."
                )
        if not meta["Sample Type"].isin(roles.to_mapping().values()).all():
            raise ValueError(
                "Sample Type must use the configured analytical role labels."
            )
        _check_ids(meta["Sample Name"], "Sample Name")
        meta["Inject Order"] = _orders(meta["Inject Order"])
        if meta["Inject Order"].isna().any():
            raise ValueError(
                "Complete every Inject Order before building a dataset."
            )
        if meta.duplicated(["Batch", "Inject Order"]).any():
            raise ValueError(
                "Injection order must identify one injection per batch."
            )
        config_keys = (
            "sample_name",
            "sample_type",
            "batch",
            "inject_order",
            "bio_group",
        )
        renames = {
            field: settings.get(key, field)
            for field, key in zip((*_FIELDS, "Bio Group"), config_keys)
            if field in meta
        }
        meta = meta.rename(columns=renames)
        if not meta.columns.is_unique:
            raise ValueError(
                "Configured acquisition fields collide with metadata columns."
            )
        return build_dataset(meta, self.project_intensity, pipeline_params)

    def write_tables(self, output_dir: str | os.PathLike) -> None:
        """Publish both standard CSVs together in a new directory. Missing
        fields remain empty.
        """
        target = os.path.abspath(os.fspath(output_dir))
        if os.path.exists(target):
            raise FileExistsError(
                f"Select a new directory for the two input tables: {target}"
            )
        parent = os.path.dirname(target)
        os.makedirs(parent, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as staging:
            bundle = os.path.join(staging, "tables")
            os.mkdir(bundle)
            self.project_intensity.to_csv(
                os.path.join(bundle, "project_intensity.csv")
            )
            self.project_meta.to_csv(
                os.path.join(bundle, "project_meta.csv"), index=False
            )
            os.rename(bundle, target)


def _check_ids(values, field):
    ids = pd.Index(values)
    if (
        ids.empty
        or ids.hasnans
        or not ids.is_unique
        or any(
            not isinstance(value, str) or not value or value.strip() != value
            for value in ids
        )
    ):
        raise ValueError(
            f"{field} requires nonempty, unique text identifiers without "
            "surrounding whitespace."
        )


def _project_csv(path, identifier):
    """Inspect the raw header before pandas can rename duplicate labels."""
    with open(path, newline="", encoding="utf-8-sig") as source:
        header = next(csv.reader(source, strict=True), [])
        if identifier is None:
            # An unnamed index column is common in DataFrame.to_csv exports.
            _check_ids(header[1:], "Intensity sample IDs")
            if header[0] in header[1:]:
                raise ValueError("Feature heading conflicts with a sample ID.")
            key = 0
        else:
            _check_ids(header, "Metadata header")
            if identifier not in header:
                raise ValueError(f"Missing sample ID column: {identifier}")
            key = header.index(identifier)
        source.seek(0)
        frame = pd.read_csv(source)
        # Read identifiers separately so literal values such as "NA" remain
        # text while pandas keeps its normal missing-value inference elsewhere.
        source.seek(0)
        identifiers = pd.read_csv(
            source, usecols=[key], dtype=str, keep_default_na=False
        ).iloc[:, 0]
        frame.isetitem(key, identifiers.to_numpy())
    if not isinstance(frame.index, pd.RangeIndex):
        raise ValueError(f"More values than column headings in {path}.")
    _check_ids(frame.iloc[:, key], identifier or "Feature ID")
    return frame


def read_project_tables(
    metadata_path: str | os.PathLike,
    intensity_path: str | os.PathLike,
    *,
    sample_name: str = "Sample Name",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read two UTF-8 project CSVs and preserve literal injection and row IDs.

    Return metadata and a features-by-injections matrix in file order.
    Leave missing-value inference enabled for measurements. Check identity
    before passing the frames to the builder, which aligns metadata by ID.
    """
    meta = _project_csv(metadata_path, sample_name)
    values = _project_csv(intensity_path, None)
    # Assign the index after parsing to avoid numeric index inference.
    intensity = values.set_index(values.columns[0])
    injections = set(meta[sample_name])
    columns = set(intensity.columns)
    if injections != columns:
        raise ValueError(
            f"Only in metadata: {sorted(injections - columns)[:5]}. "
            f"Only in intensity: {sorted(columns - injections)[:5]}."
        )
    return meta, intensity


def _orders(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="raise")
    known = values.dropna()
    if not np.isfinite(known).all() or not known.mod(1).eq(0).all():
        raise ValueError("Inject Order requires finite integer positions.")
    return values.astype("Int64")


def _text_table(path, *, msdial=False, unnamed_row_names=False):
    """Read literal fields, keeping native pre-header rows and rejecting ragged
    records.
    """
    ext = os.path.splitext(os.fspath(path))[1].lower()
    if ext not in {".csv", ".tsv", ".txt"}:
        raise ValueError(
            "Select a CSV, TSV or tab-delimited TXT feature table or manifest."
        )
    with open(path, newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(
            source, delimiter="," if ext == ".csv" else "\t", strict=True
        )
        header = next(reader, [])
        preamble = {}
        while msdial and header and not header[0]:
            marker = next(
                (i for i, value in enumerate(header) if value.strip()), None
            )
            if (
                marker is None
                or header[marker] not in _MSDIAL_FIELDS
                or header[marker] in preamble
            ):
                raise ValueError(
                    "Unrecognized or duplicate MS-DIAL metadata row before "
                    "Alignment ID."
                )
            preamble[header[marker]] = (marker, header)
            header = next(reader, [])
        if unnamed_row_names:
            if not header or header[0] != "":
                raise ValueError(
                    "Expected XCMS/R feature row names in the unnamed first "
                    "column."
                )
            header[0] = "Row.names"
        _check_ids(header, "Table header")
        records = []
        for row in reader:
            if len(row) != len(header):
                raise ValueError(
                    f"Unequal column count at line {reader.line_num} of {path}."
                )
            records.append(row)
        if not records:
            raise ValueError(f"No data rows in {path}.")
    return pd.DataFrame(records, columns=header), preamble


def _merge_manifest(samples, embedded, supplied):
    meta = pd.DataFrame(embedded, index=pd.Index(samples, name="Sample Name"))
    if supplied is not None:
        external = (
            supplied.copy()
            if isinstance(supplied, pd.DataFrame)
            else _text_table(supplied)[0]
        )
        if "Sample Name" not in external or not external.columns.is_unique:
            raise ValueError(
                "Supply a standard acquisition manifest with a unique Sample "
                "Name column."
            )
        _check_ids(external["Sample Name"], "Manifest Sample Name")
        external = external.set_index("Sample Name")
        if set(external.index) != set(meta.index):
            raise ValueError(
                "Manifest and exported injection IDs must match exactly. "
                "Select the same acquisitions."
            )
        external = external.reindex(meta.index)
        for field in external.columns:
            incoming = external[field]
            if field in _FIELDS:
                incoming = incoming.replace(list(_MISSING), pd.NA)
            if field == "Inject Order":
                incoming = _orders(incoming)
            if field not in meta:
                meta[field] = incoming
                continue
            prior = meta[field]
            both = prior.notna() & incoming.notna()
            if not prior[both].astype(str).eq(incoming[both].astype(str)).all():
                raise ValueError(
                    f"The run sheet conflicts with embedded {field}."
                )
            meta[field] = prior.combine_first(incoming)
    for field in _FIELDS[1:]:
        if field not in meta:
            meta[field] = pd.NA
    return meta.reset_index()


def _assemble(
    table, id_field, mapping, embedded, sample_metadata, missing_tokens
):
    if id_field not in table:
        raise ValueError(
            f"No {id_field!r} feature identifier. Re-export the stable "
            "upstream feature IDs."
        )
    _check_ids(table[id_field], "Feature ID")
    _check_ids(list(mapping.values()), "Exported sample IDs")
    if id_field in mapping or not set(mapping).issubset(table):
        raise ValueError(
            "Selected intensity columns must exist and be distinct from the "
            "feature ID."
        )
    if isinstance(missing_tokens, str):
        raise TypeError(
            "missing_tokens must be a sequence of complete field values."
        )
    values = table.set_index(id_field).loc[:, list(mapping)]
    missing = values.isin(missing_tokens)
    intensity = values.mask(missing).apply(pd.to_numeric, errors="raise")
    array = intensity.to_numpy(dtype=float)
    if np.isinf(array).any() or not np.array_equal(
        np.isnan(array), missing.to_numpy()
    ):
        raise ValueError(
            "Intensity entries must be finite numbers or declared missing "
            "tokens."
        )
    intensity = intensity.rename(columns=mapping).rename_axis(
        index="Metabolite", columns="Sample Name"
    )
    if "Metabolite" in intensity.columns:
        raise ValueError(
            "The injection identifier Metabolite collides with the standard "
            "CSV index header."
        )
    meta = _merge_manifest(intensity.columns, embedded, sample_metadata)
    return UpstreamFeatureTable(intensity, meta)


def read_msdial(
    path, *, sample_metadata=None, missing_tokens=_MISSING
) -> UpstreamFeatureTable:
    """Read an aligned MS-DIAL text matrix with Class, Type and Injection order
    header rows.
    """
    table, preamble = _text_table(path, msdial=True)
    if "Alignment ID" not in table or not {
        "Class",
        "Type",
        "Injection order",
    }.issubset(preamble):
        raise ValueError(
            "Select an MS-DIAL alignment text export with Alignment ID and "
            "acquisition header rows."
        )
    marker, order_row = preamble["Injection order"]
    if any(
        i != marker or len(row) != len(table.columns)
        for i, row in preamble.values()
    ):
        raise ValueError(
            "MS-DIAL acquisition header rows and feature columns are "
            "misaligned."
        )
    # These alignment profiles define an acquisition field for each header
    # following the metadata marker. Never silently discard one based on blanks.
    positions = list(range(marker + 1, len(order_row)))
    if any(
        all(row[i] in _MISSING for _, row in preamble.values())
        for i in positions
    ):
        raise ValueError(
            "Ambiguous MS-DIAL column after the metadata marker. Export "
            "acquisition columns only."
        )
    mapping = {table.columns[i]: table.columns[i] for i in positions}
    embedded = {
        _MSDIAL_FIELDS[key]: pd.Series(
            [row[i] for i in positions],
            index=list(mapping),
            dtype="object",
        ).replace(list(_MISSING), pd.NA)
        for key, (_, row) in preamble.items()
    }
    embedded["Inject Order"] = _orders(embedded["Inject Order"])
    return _assemble(
        table,
        "Alignment ID",
        mapping,
        embedded,
        sample_metadata,
        missing_tokens,
    )


def read_mzmine(
    path, *, measure="area", sample_metadata=None, missing_tokens=_MISSING
) -> UpstreamFeatureTable:
    """Read MZmine 2/3 wide feature lists with row ID and file-name Peak
    area/height columns.
    """
    if measure not in {"area", "height"}:
        raise ValueError("Select measure='area' or 'height'.")
    table, _ = _text_table(path)
    suffix = " Peak " + measure
    mapping = {c: c[: -len(suffix)] for c in table if c.endswith(suffix)}
    if not mapping:
        raise ValueError(f"No MZmine columns ending with {suffix!r}.")
    return _assemble(
        table, "row ID", mapping, {}, sample_metadata, missing_tokens
    )


def read_xcms(
    path,
    *,
    feature_id_column="Row.names",
    sample_columns: Sequence[str] | None = None,
    sample_metadata=None,
    missing_tokens=_MISSING,
) -> UpstreamFeatureTable:
    """Read a delimited XCMS featureValues matrix with explicit feature and
    sample identifiers.
    """
    # Base R can write the row-name values under an empty first header.
    # Opt into that convention explicitly. Other empty headers stay invalid.
    table, _ = _text_table(path, unnamed_row_names=feature_id_column == "")
    if feature_id_column == "":
        feature_id_column = "Row.names"
    if sample_columns is None:
        columns = [
            c
            for c in table
            if c != feature_id_column and c not in _XCMS_ANNOTATIONS
        ]
        if not all(
            re.search(r"\.(?:cdf|mzxml|mzml|raw)$", c, re.I) for c in columns
        ):
            raise ValueError(
                "Specify sample_columns when acquisition names or annotation "
                "fields are ambiguous."
            )
    else:
        if isinstance(sample_columns, str):
            raise TypeError(
                "Pass sample_columns as a sequence of acquisition headers."
            )
        columns = list(sample_columns)
    _check_ids(columns, "XCMS acquisition columns")
    return _assemble(
        table,
        feature_id_column,
        {c: c for c in columns},
        {},
        sample_metadata,
        missing_tokens,
    )
