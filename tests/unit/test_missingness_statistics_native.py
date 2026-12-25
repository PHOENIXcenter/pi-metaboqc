"""Distribution kernels use explicit reproducible resampling contracts."""

from functools import partial
from itertools import permutations

import numpy as np
import pytest
from scipy.special import ndtri
from scipy.stats import kstest, norm

from pimqc.statistics._r_random import RRandom
from pimqc.statistics.missingness import (
    _fit_truncated_normal,
    _ks_pvalue,
    cucconi_statistic,
    cucconi_test,
    truncated_ks_statistic,
    truncated_ks_test,
)


def test_cucconi_permutations_match_brute_force_with_ties():
    """Compare Cucconi permutation results with exact enumeration for tied
    data.
    """
    x, y = [1.0, 1.0, 3.0], [2.0, 4.0]
    plan = np.array(list(permutations(range(5))))
    pool = np.array(x + y)
    null = [cucconi_statistic(pool[p[:3]], pool[p[3:]]) for p in plan]
    actual = cucconi_test(x, y, permutations=plan)
    assert actual.p_value == np.mean(np.array(null) >= actual.statistic)
    assert actual.completed_replicates == 120
    assert actual.resampling_source == "shared_permutations"
    assert actual.p_value * 120 == round(actual.p_value * 120)


def test_finite_filtering_matches_explicit_cleanup_and_does_not_mutate():
    """Check that finite filtering matches cleanup on copies of the input
    arrays.
    """
    x = np.array([1.0, np.nan, 2.0, np.inf, 3.0])
    y = np.array([1.0, 2.0, 4.0, np.nan])
    before = x.copy()
    result = cucconi_test(x, y, seed=17, reps=23)
    cleaned = cucconi_test([1, 2, 3], [1, 2, 4], seed=17, reps=23)
    assert result.statistic == cleaned.statistic
    assert result.p_value == cleaned.p_value
    assert result.n_removed == 3
    np.testing.assert_array_equal(before, x)


def test_cucconi_reproduces_nonpar_missing_rank_reference():
    """Match nonpar 0.1-3 after set.seed(361), keeping the two NA positions."""
    result = cucconi_test(
        [3, np.nan, 1, np.nan, 3, 7, 9],
        [2, 3, 4, 5, 7],
        seed=361,
        rank_missing_last=True,
        random_stream=RRandom(361),
    )
    assert result.n_observed == 5
    assert result.details["n_ranked_observations"] == 7
    assert result.n_removed == 0
    assert result.statistic == pytest.approx(1.48399725274725)
    assert result.p_value == 0.234


def test_invalid_permutation_and_constant_inputs_are_explicit():
    """Reject malformed permutation plans and report unevaluable samples."""
    with pytest.raises(ValueError, match="every index"):
        cucconi_test([1, 2], [3, 4], permutations=[[0, 0, 1, 2]])
    assert cucconi_test([1, 1], [1, 1]).status == "insufficient_evidence"
    assert cucconi_test([np.nan], [2, 3]).p_value is None


@pytest.mark.parametrize("threshold", [-np.inf, -0.5, 0.0])
def test_truncated_ks_equals_conditional_cdf_formula(threshold):
    """Compare the truncated KS statistic with the scaled conditional-CDF
    distance.
    """
    values = np.array([0.2, 0.4, 0.4, 1.2, 2.0])
    fh = norm.cdf(threshold)
    expected = kstest(values, lambda x: (norm.cdf(x) - fh) / (1 - fh))
    actual = truncated_ks_statistic(
        values, mean=0.0, sd=1.0, threshold=threshold
    )
    assert actual == pytest.approx(np.sqrt(len(values)) * expected.statistic)


def test_ks_exact_strict_exceedance_and_original_stop_index():
    """Check strict Monte Carlo exceedances and the R stopping index."""
    assert _ks_pvalue(1.0, [1.0, 2.0, 1.0], 0) == (1 / 3, 3, 3)
    assert _ks_pvalue(1.0, [0.0, 2.0, 0.0, 2.0], 0.2) == (1 / 3, 3, 2)
    assert _ks_pvalue(1.0, [0.0, 0.0], 1) == (0.0, 2, 2)


def test_ks_shared_uniform_plan_decouples_result_from_seed():
    """Reproduce the simulated KS result across seeds using fixed uniform
    draws.
    """
    values = [0.1, 0.2, 0.8, 1.0, 1.4, 2.0]
    plan = np.random.default_rng(83).uniform(0.001, 0.999, size=(30, 6))
    a = truncated_ks_test(
        values,
        mean=0.0,
        sd=1.0,
        threshold=0.0,
        uniforms=plan,
        seed=3,
        refit=False,
        tol=0,
    )
    b = truncated_ks_test(
        values,
        mean=0.0,
        sd=1.0,
        threshold=0.0,
        uniforms=plan,
        seed=75,
        refit=False,
        tol=0,
    )
    assert a.p_value == b.p_value
    assert a.statistic == b.statistic
    assert a.completed_replicates == 30
    assert a.details["r_sim_no"] == 30


def test_ks_failed_refit_does_not_drop_simulation_or_return_partial_p():
    """Report the first failed simulated refit and withhold its p-value."""

    def failed_estimator(*args):
        raise RuntimeError("test failure")

    result = truncated_ks_test(
        [0.1, 0.3, 0.4, 1.0], mean=0.0, sd=1.0, estimator=failed_estimator
    )
    assert result.status == "failed"
    assert result.p_value is None
    assert result.completed_replicates == 0
    assert result.details["failed_simulation"] == 0


def test_ks_rejects_invalid_reference_or_below_threshold():
    """Check invalid reference parameters and observations below truncation."""
    with pytest.raises(ValueError, match="below threshold"):
        truncated_ks_test([-1, 1], mean=0.0, sd=1.0, threshold=0.0)
    with pytest.raises(ValueError, match="sd > 0"):
        truncated_ks_statistic([1, 2], mean=0.0, sd=0.0)
    assert truncated_ks_test([1, 1], mean=0.0, sd=1.0).p_value is None


def test_ks_real_bfgs_refits_complete_on_identifiable_reference():
    """Exercise the actual BFGS refits on an identifiable truncated normal
    sample.
    """
    values = np.linspace(-1.8, 1.8, 40)
    result = truncated_ks_test(
        values, mean=0.0, sd=1.0, threshold=-2.0, sim=5, seed=1, tol=0
    )
    assert result.status == "ok", result.reason
    assert result.completed_replicates == 5
    assert 0 <= result.p_value <= 1


@pytest.mark.parametrize(
    ("scale", "statistic", "p_value"),
    [
        (1.15, 1.359313166867187, 0.04),
        (1.20, 1.071765924813676, 0.19),
    ],
)
def test_ks_raw_scale_refits_match_truncgof_reference(
    scale, statistic, p_value
):
    """Match truncgof 0.6-0 at raw intensity scales with set.seed(101107)."""
    values = 10000 + scale * 20000 * ndtri(np.linspace(0.5, 0.98, 188))
    result = truncated_ks_test(
        values,
        mean=18000,
        sd=22000,
        threshold=10000,
        seed=101107,
        random_stream=RRandom(101107),
        estimator=partial(_fit_truncated_normal, legacy_stopping=True),
    )
    assert result.status == "ok", result.reason
    assert result.statistic == pytest.approx(statistic)
    assert result.p_value == p_value
    assert result.completed_replicates == 100
