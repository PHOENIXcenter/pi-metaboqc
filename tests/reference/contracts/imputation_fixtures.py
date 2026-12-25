"""Build isolated input tables for imputation tests."""


def _dataset_with_missing_values():
    """Reuse the public test dataset builder used by audit regressions."""
    from tests.datasets import regression_dataset as _dataset

    return _dataset(missing=True)
