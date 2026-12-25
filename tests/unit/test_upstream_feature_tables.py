"""Contracts for reading quantified upstream exports and building native
datasets.
"""

import os

import pandas as pd
import pytest

from pimqc import MetaboDataset
from pimqc.io import read_msdial, read_mzmine, read_project_tables, read_xcms


def write_text(directory, name, text):
    """Write an upstream export with its original delimiters and line
    endings.
    """
    path = os.path.join(directory, name)
    with open(path, "w", encoding="utf-8", newline="") as stream:
        stream.write(text)
    return path


def test_msdial_preserves_ids_and_embedded_metadata(tmp_path):
    """Preserve MS-DIAL identifiers, missing values and injection metadata."""
    path = write_text(
        tmp_path,
        "alignment.txt",
        "\tClass\t2\t1\n\tType\tSample\tQC\n\tInjection order\t8\t7\n"
        "Alignment ID\tAverage Mz\ta\tb\n0007\t150.1\t0\tNA\n",
    )
    table = read_msdial(path)
    assert table.project_intensity.index.tolist() == ["0007"]
    assert table.project_intensity.loc["0007", "a"] == 0
    assert pd.isna(table.project_intensity.loc["0007", "b"])
    assert table.project_meta["Batch"].isna().all()
    assert table.project_meta["Inject Order"].tolist() == [8, 7]
    assert table.project_meta["MS-DIAL Class"].tolist() == ["2", "1"]
    with pytest.raises(ValueError, match="Batch"):
        table.to_dataset()
    conflicting = pd.DataFrame(
        {"Sample Name": ["b", "a"], "Inject Order": [71, 8]}
    )
    with pytest.raises(ValueError, match="conflicts"):
        read_msdial(path, sample_metadata=conflicting)


def test_mzmine_selects_one_measure_and_builds_from_run_sheet(tmp_path):
    """Select one MZmine measurement and attach the supplied sample metadata."""
    path = write_text(
        tmp_path,
        "features.csv",
        "row ID,row m/z,A.raw Peak area,A.raw Peak height,B.raw Peak area,"
        "B.raw Peak height\n"
        "001,120,42,3,19,2\n002,140,14,8,15,9\n",
    )
    run_sheet = write_text(
        tmp_path,
        "sample_sheet.tsv",
        "Sample Name\tBatch\tInject Order\tSample "
        "Type\nB.raw\tB1\t6\tQC\nA.raw\tB1\t5\tSample\n",
    )
    table = read_mzmine(path, measure="height", sample_metadata=run_sheet)
    assert table.project_meta["Sample Name"].tolist() == ["A.raw", "B.raw"]
    assert table.project_intensity.loc["001"].tolist() == [3, 2]
    native = table.to_dataset()
    assert isinstance(native, MetaboDataset)
    assert native.intensity.columns.tolist() == ["A.raw", "B.raw"]
    target = os.path.join(tmp_path, "converted")
    table.write_tables(target)
    assert sorted(os.listdir(target)) == [
        "project_intensity.csv",
        "project_meta.csv",
    ]
    with pytest.raises(FileExistsError):
        table.write_tables(target)


def test_xcms_rejects_uncertain_columns_and_preserves_declared_gaps(tmp_path):
    """Reject ambiguous XCMS columns and preserve declared missing tokens."""
    path = write_text(
        tmp_path, "peaks.tsv", "feature_id\tsample\tABC\tXYZ\nFT01\t2\tND\t25\n"
    )
    with pytest.raises(ValueError, match="sample_columns"):
        read_xcms(path, feature_id_column="feature_id")
    result = read_xcms(
        path,
        feature_id_column="feature_id",
        sample_columns=["ABC", "XYZ"],
        missing_tokens=("", "ND"),
    )
    assert list(result.project_intensity.columns) == ["ABC", "XYZ"]
    assert pd.isna(result.project_intensity.loc["FT01", "ABC"])


def test_xcms_explicit_unnamed_feature_id_column(tmp_path):
    """Read an unnamed feature identifier column only when explicitly
    selected.
    """
    path = write_text(
        tmp_path,
        "devset.csv",
        ",mz,rt,injection1,injection2\n001,100,20,1,NA\n",
    )
    with pytest.raises(ValueError, match="header"):
        read_xcms(path)
    result = read_xcms(
        path, feature_id_column="", sample_columns=["injection1", "injection2"]
    )
    assert result.project_intensity.index.tolist() == ["001"]
    assert result.project_intensity.columns.tolist() == [
        "injection1",
        "injection2",
    ]


@pytest.mark.parametrize(
    "header,record,error",
    [
        ("row m/z,s.raw Peak area", "100.0,1", "feature identifier"),
        ("row ID,s.raw Peak area,s.raw Peak area", "a,1,2", "unique"),
        ("row ID,s.raw Peak area", "a,inf", "finite"),
        ("row ID,s.raw Peak area", "a,1,2", "column count"),
        ("row ID,s.raw Peak area", "a,1\na,2", "unique"),
    ],
)
def test_mzmine_rejects_ambiguous_identity_and_invalid_values(
    tmp_path, header, record, error
):
    """Reject ambiguous MZmine identities and malformed measurements."""
    path = write_text(tmp_path, "features.csv", f"{header}\n{record}\n")
    with pytest.raises(ValueError, match=error):
        read_mzmine(path)


def test_project_csv_roundtrip_preserves_literal_ids(tmp_path):
    """Keep distinct numeric-looking IDs and literal NA after conversion."""
    raw = write_text(
        tmp_path,
        "features.csv",
        "Row.names,001,1,NA\n001,1,2,NA\n1,4,5,6\nNA,7,8,9\n",
    )
    sheet = write_text(
        tmp_path,
        "meta.csv",
        "Sample Name,Sample Type,Batch,Inject Order\n"
        "NA,Blank,B1,3\n1,QC,B1,2\n001,Sample,B1,1\n",
    )
    exported = read_xcms(
        raw, sample_columns=["001", "1", "NA"], sample_metadata=sheet
    )
    target = tmp_path / "converted"
    exported.write_tables(target)
    meta, matrix = read_project_tables(
        target / "project_meta.csv", target / "project_intensity.csv"
    )
    assert list(matrix.index) == list(matrix.columns) == ["001", "1", "NA"]
    assert meta["Sample Name"].tolist() == list(matrix.columns)
    assert pd.isna(matrix.loc["001", "NA"])
    assert matrix.loc["1", "NA"] == 6
    from pimqc import MetaboDatasetBuilder

    data = MetaboDatasetBuilder(meta, matrix).run_build().data
    assert data.intensity.index.tolist() == ["001", "1", "NA"]
    assert data.intensity.columns.tolist() == ["001", "1", "NA"]


@pytest.mark.parametrize(
    "header, rows, match",
    [
        ("ID,A,A", "x,1,2", "Intensity sample IDs"),
        ("ID,A,B", "x,1,2\nx,2,3", "Feature ID"),
        ("ID,A,B", ",1,2", "Feature ID"),
        ("ID,A,B", " x,1,2", "Feature ID"),
        ("ID,A,C", "x,1,2", "Only in metadata"),
    ],
)
def test_invalid_project_ids_are_rejected(tmp_path, header, rows, match):
    """Identify ambiguous rows and columns before automatic renaming."""
    meta = write_text(tmp_path, "meta.csv", "Sample Name\nA\nB\n")
    path = write_text(tmp_path, "int.csv", f"{header}\n{rows}\n")
    with pytest.raises(ValueError, match=match):
        read_project_tables(meta, path)
