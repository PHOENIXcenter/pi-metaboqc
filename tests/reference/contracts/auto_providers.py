"""Simulate correction backends without starting R."""

import numpy as np


def _auto_providers(monkeypatch, *, serrf_oof=True):
    """Exercise mixed AUTO scheduling without optional R dependencies."""
    from pimqc.processing.correction import analysis

    calls = []

    def provider(name):
        class Provider:
            def __init__(self, **kwargs):
                self.name = name
                calls.append((name, kwargs))
                self.provenance = {
                    "implementation": "r",
                    "method": name,
                    "parameters": {"provider": name},
                }
                self.diagnostics = {
                    "effective_folds_by_batch": {"B1": 3},
                    "validation": "held-out QC predictions",
                }

            def fit_transform(self, frame=None, *args, **kwargs):
                if frame is None:
                    frame = kwargs["intensity_df"]
                full = frame.copy()
                qc = full.columns.get_level_values("Sample Type") == "QC"
                if name == "QC-RSC":
                    factors = np.linspace(0.98, 1.02, int(qc.sum()))
                    full.loc[:, qc] = (
                        frame.loc[:, qc].to_numpy() * factors[None, :]
                    )
                else:
                    full.loc[:, qc] = np.repeat(
                        full.loc[:, qc].mean(axis=1).to_numpy()[:, None],
                        qc.sum(),
                        axis=1,
                    )
                oof = (
                    full.copy()
                    if ((name == "SERRF" and serrf_oof) or name == "QC-RSC")
                    else None
                )
                if oof is not None and serrf_oof == "invalid":
                    oof.loc[:, qc] = np.nan
                if oof is not None and serrf_oof in ("unchanged", "improved"):
                    oof = frame.copy()
                    if name == "SERRF" and serrf_oof == "improved":
                        oof = 0.5 * full + 0.5 * frame
                stage = "QC-RSC corrected" if name == "QC-RSC" else name
                return {stage: (full, oof)}

        return Provider

    class Regression:
        def __init__(self, method, **kwargs):
            self.name = method
            calls.append((method, kwargs))
            expected = (
                "r" if method in {"QC-RLSC", "QC-SVR", "QC-RFSC"} else "python"
            )
            assert kwargs["implementation"] == expected
            self.provenance = (
                {"implementation": "r", "parameters": {}}
                if expected == "r"
                else {}
            )

        def fit_transform(self, intensity_df, **kwargs):
            return {self.name: (intensity_df.copy(), intensity_df.copy())}

    def no_native(*args, **kwargs):
        raise AssertionError("An R candidate fell back to native execution")

    for method, r_name, native in (
        ("SERRF", "SERRFRCorrector", "SERRFCorrector"),
        ("RUV-III", "RUVIIIRCorrector", "RUVCorrector"),
        ("WaveICA 2.0", "WaveICARCorrector", "WaveICA2Corrector"),
        (
            "MetaNorm-rLOESS",
            "MetanormRLOESSCorrector",
            "NativeMetaNormRLOESSCorrector",
        ),
    ):
        monkeypatch.setattr(analysis, r_name, provider(method))
        monkeypatch.setattr(analysis, native, no_native)

    def gam_provider(*, model, **options):
        return provider(f"MetaNorm-{model}")(**options)

    monkeypatch.setattr(analysis, "MetanormGAMCorrector", gam_provider)
    monkeypatch.setattr(analysis, "TIGERCorrector", provider("TIGER"))
    monkeypatch.setattr(
        analysis, "CubicSplineCorrector", provider("Cubic spline correction")
    )
    monkeypatch.setattr(analysis, "QCRSCCorrector", provider("QC-RSC"))
    monkeypatch.setattr(analysis, "RegressionCorrector", Regression)
    return calls
