"""Check native QRILC and BPCA on degenerate or unobserved inputs."""

import pytest

from tests.imputation_checks import check_empty_sample, check_degenerate_tail


@pytest.mark.parametrize("bound", [None, 4.0])
def test_qrilc_degenerate_tail_respects_censoring_evidence(bound):
    """Check QRILC delivery with and without a documented upper bound."""
    check_degenerate_tail(bound, "python")


def test_bpca_excludes_empty_sample_before_fit():
    """Exclude unobserved sample columns from the BPCA fit."""
    check_empty_sample("python")
