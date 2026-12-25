"""Check pmp QC-RSC adapter defaults and Blank handling."""

import pandas as pd

from pimqc.processing.correction import qcrsc
from pimqc.processing.correction.qcrsc import QCRSCCorrector
from tests.correction_fixtures import qc_rsc_full as _full
from tests.correction_fixtures import qc_rsc_inputs as _inputs


def test_r_qc_rsc_uses_pmp_defaults_and_excludes_blanks(monkeypatch):
    """Check pmp defaults and the non-Blank columns sent to QCRSC."""
    frame, batch, qc, orders, blank = _inputs()
    monkeypatch.setattr(
        qcrsc,
        "require_r_functions",
        lambda requirements: {
            "packages": {"pmp": {"version": "1.26.0", "path": "test"}}
        },
    )
    calls = []

    def fake_run(data, **kwargs):
        calls.append((data.copy(), kwargs))
        return data.copy(), {"implementation": "r"}

    monkeypatch.setattr(qcrsc, "run_r_function", fake_run)
    corrected = _full(
        QCRSCCorrector(implementation="r"), frame, batch, qc, orders, blank
    )

    passed, call = calls[0]
    assert not any(passed.columns.isin(frame.columns[blank]))
    assert call["package"] == "pmp"
    assert call["function"] == "pmp::QCRSC"
    assert call["parameters"]["is_full"] is True
    assert (
        QCRSCCorrector(implementation="r").provenance["parameters"]["spar"] == 0
    )
    assert call["parameters"]["classes"] == ["QC"] * 8 + ["Sample"] * 3
    pd.testing.assert_frame_equal(corrected.loc[:, blank], frame.loc[:, blank])
