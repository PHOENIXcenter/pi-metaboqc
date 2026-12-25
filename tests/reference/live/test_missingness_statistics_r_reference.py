"""Compare Python kernels to original R sources with shared random plans.

Set PIMQC_MISSINGNESS_R_SOURCE_DIR to a directory containing the unchanged
ks.test.R/mctest.R/cdens.R and tpepler/nonpar Cucconi source files. Reference
sources are obtained separately; tests never download or install packages.
truncgof's tiny C exceedance loop is interpreted in R below to avoid requiring
an archived binary/R compiler. Statistic callbacks and BFGS fitting execute
the original R functions. No R dependency enters production filtering.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from pimqc.statistics.missingness import cucconi_test, truncated_ks_test


@pytest.fixture(scope="module")
def reference():
    """Load the configured R sources in an isolated environment for parity
    checks.
    """
    source = os.environ.get("PIMQC_MISSINGNESS_R_SOURCE_DIR")
    if not source or not (Path(source) / "ks.test.R").is_file():
        pytest.skip("Original missingness test R sources not configured.")
    ro = pytest.importorskip("rpy2.robjects")
    loader = ro.r(r"""function(path) {
      e <- new.env(parent=globalenv())
      for (name in c("cdens.R", "ks.test.R", "cucconi.test.R",
                     "cucconi.teststat.R", "cucconi.dist.perm.R"))
        sys.source(file.path(path,name),envir=e)
      # Same > comparison, proportion and stopping counter as pvalue.c.
      e$.pvalue <- function(indices,fn,rho,TS,tol) {
        previous <- 2; k <- 0
        for (i in seq_along(indices)) {
          value <- fn(indices[[i]])
          if (value > TS) k <- k+1
          probability <- k/i
          if (abs(probability-previous)<tol && probability>0 && probability<1)
            return(c(i-1,probability))
          previous <- probability
        }
        c(length(indices),probability)
      }
      text <- paste(readLines(file.path(path,"mctest.R")),collapse="\n")
      text <- sub('.Call("pvalue",', '.pvalue(',text,fixed=TRUE)
      eval(parse(text=text),envir=e)
      e
    }""")
    return ro, loader(str(Path(source).resolve()).replace("\\", "/"))


def r_matrix(ro, values):
    """Pass rows to R in the same order as the NumPy reference plan."""
    return ro.r.matrix(
        ro.FloatVector(values.ravel()), nrow=values.shape[0], byrow=True
    )


def test_cucconi_original_permutation_function_matches_shared_plan(reference):
    """Compare Cucconi statistics and p-values under identical permutations."""
    ro, env = reference
    x = np.array([1.0, 1.0, 2.0, 3.0, 5.0])
    y = np.array([2.0, 3.0, 4.0, 4.0, 7.0, 8.0])
    plan = np.array(
        [
            np.random.default_rng(i).permutation(len(x) + len(y))
            for i in range(67)
        ]
    )
    original = ro.r(r"""function(e,x,y,plan) {
      i <- 0L
      e$sample <- function(...) {i <<- i+1L; as.integer(plan[i,])}
      original <- e$cucconi.dist.perm
      e$cucconi.dist.perm <- function(x,y) original(x,y,reps=nrow(plan))
      on.exit({e$cucconi.dist.perm <- original; rm("sample",envir=e)})
      value <- e$cucconi.test(x,y)
      c(value$C,value$p.value)
    }""")(env, ro.FloatVector(x), ro.FloatVector(y), r_matrix(ro, plan + 1))
    actual = cucconi_test(x, y, permutations=plan)
    np.testing.assert_allclose(
        [actual.statistic, actual.p_value],
        np.asarray(original),
        atol=1e-13,
    )


@pytest.mark.parametrize("refit", [False, True])
def test_original_truncated_ks_shared_uniforms_and_refit(reference, refit):
    """Match the R statistic and simulation counter for both refit settings."""
    ro, env = reference
    values = np.linspace(-1.8, 1.8, 40)
    plan = np.random.default_rng(1).random((5, len(values)))
    original = ro.r(r"""function(e,x,uniforms,refit) {
      stream <- as.vector(t(uniforms)); offset <- 0L
      e$runif <- function(n) {
        ids <- offset+seq_len(n); offset <<- offset+n; stream[ids]
      }
      on.exit(rm("runif",envir=e))
      estimator <- if(refit) NA else "list(mean=0,sd=1)"
      value <- e$ks.test(x,"pnorm",list(mean=0,sd=1),H=-2,
                         sim=nrow(uniforms),tol=0,estfun=estimator)
      c(value$statistic,value$p.value,value$sim.no)
    }""")(env, ro.FloatVector(values), r_matrix(ro, plan), refit)
    actual = truncated_ks_test(
        values,
        mean=0.0,
        sd=1.0,
        threshold=-2.0,
        uniforms=plan,
        refit=refit,
        tol=0,
    )
    assert actual.status == "ok", actual.reason
    np.testing.assert_allclose(
        [actual.statistic, actual.p_value, actual.details["r_sim_no"]],
        np.asarray(original),
        atol=1e-12,
    )
