"""Cubic smoothing spline correction on global or batchwise injection order."""

from dataclasses import replace
from functools import lru_cache

import numpy as np
import pandas as pd
import scipy
from scipy.interpolate import BSpline
from scipy.linalg import LinAlgError, solveh_banded
from scipy.optimize import minimize_scalar

from ..numeric_domain import require_raw_correction_scale
from .execution import CorrectionFoldPlan, run_correction_validation
from .qc_validation import QC_SUPPORT_POLICY, build_feature_batch_qc_support


CUBIC_SPLINE = "Cubic spline correction"
NOTAME_COMMIT = "d4e59e4937a1bac857e58ff2216b8186bc36d54b"
DEFAULT_SPAR_RANGE = (0.5, 1.5)


def spline_fitting_batches(batches, order, scope):
    """Validate the acquisition coordinate and assign each spline its training
    domain.
    """
    batches = np.asarray(batches)
    order = np.asarray(order, dtype=float)
    if (
        order.shape != batches.shape
        or not np.isfinite(order).all()
        or pd.isna(batches).any()
    ):
        raise ValueError(
            "Cubic spline correction requires aligned Batch labels and "
            "finite injection orders."
        )
    if scope == "batch":
        return batches
    # Interleaved batches can share a globally ordered acquisition. A position
    # actually reused by different batches cannot identify a single injection.
    coordinate_batches = pd.DataFrame(
        {"order": order, "batch": batches}
    ).groupby("order")["batch"]
    if (coordinate_batches.nunique() > 1).any():
        raise ValueError(
            "Observed injection-order positions are reused across batches. "
            "Supply a common acquisition "
            "coordinate for the global spline, or set spline_scope='batch'."
        )
    return np.repeat("global", len(batches))


def spline_training_policy(policy):
    """Apply the four-distinct-order constraint to Full and every training
    fold.
    """
    full_min = max(4, policy.min_qc_for_correction)
    return replace(
        policy,
        min_qc_for_correction=full_min,
        min_distinct_orders=max(4, policy.min_distinct_orders),
        min_qc_for_oof=max(full_min + 1, policy.min_qc_for_oof),
    )


_R_SPLINE = r"""
function(mat, params) {
    spline <- getFromNamespace(".calc_cubic_spline", "notame")
    metadata <- data.frame(Injection_order=params$order,
                           QC=ifelse(params$training_qc, "QC", "Sample"))
    result <- matrix(NA_real_, nrow=nrow(mat), ncol=ncol(mat))
    errors <- rep("", nrow(mat))
    for (i in seq_len(nrow(mat))) {
        result[i, ] <- tryCatch(
            exp(spline(mat[i, ], metadata, TRUE, params$spar,
                       params$spar_lower, params$spar_upper)),
            error=function(e) {
                errors[i] <<- conditionMessage(e)
                rep(NA_real_, ncol(mat))
            })
    }
    attr(result, "pimqc_diagnostics") <- list(errors=as.list(errors))
    result
}
"""


def _training_order_groups(order, support_policy=QC_SUPPORT_POLICY):
    permutation = np.argsort(order, kind="stable")
    ordered = order[permutation]
    if len(ordered) < support_policy.min_qc_for_correction:
        raise ValueError(
            "The spline has fewer observed training QCs than configured."
        )
    lower_quartile, upper_quartile = np.percentile(ordered, [25, 75])
    tolerance = 1e-6 * (upper_quartile - lower_quartile)
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("The spline requires nonzero training-order IQR.")
    bins = np.rint((ordered - ordered.mean()) / tolerance)
    first = np.r_[True, np.diff(bins) != 0]
    distinct = ordered[first]
    # stats::smooth.spline requires four distinct x values; its mapping
    # from spar to lambda has no interior basis columns with only three.
    required_orders = max(4, support_policy.min_distinct_orders)
    if len(distinct) < required_orders:
        raise ValueError(
            f"The spline requires at least {required_orders} distinct "
            "training QC orders."
        )
    return distinct, np.cumsum(first)[np.argsort(permutation)] - 1


def _banded(matrix):
    """Pack the four upper diagonals of a cubic-spline normal matrix."""
    bands = np.zeros((4, len(matrix)))
    for offset in range(4):
        bands[3 - offset, offset:] = np.diag(matrix, k=offset)
    return bands


def _default_knot_count(n):
    """Reproduce stats:::.nknots.smspl for the number of distinct orders."""
    if n < 50:
        return n
    for start, stop, low, high in (
        (50, 200, 50, 100),
        (200, 800, 100, 140),
        (800, 3200, 140, 200),
    ):
        if n < stop:
            a, b = np.log2(low), np.log2(high)
            return int(2.0 ** (a + (b - a) * (n - start) / (stop - start)))
    return int(200 + (n - 3200) ** 0.2)


class _SplineDesign:
    """R-style cubic basis, weight aggregation and penalty scaling."""

    def __init__(
        self, order, support_policy=QC_SUPPORT_POLICY, *, all_knots=True
    ):
        """Group duplicate training orders and prepare spline weights."""
        distinct, self.groups = _training_order_groups(order, support_policy)
        self.sample_count = len(order)
        self.weights = np.bincount(self.groups)
        self.start = distinct[0]
        self.width = distinct[-1] - self.start
        scaled = (distinct - self.start) / self.width
        breaks = scaled
        if not all_knots and len(scaled) >= 50:
            # R uses truncated, one-based seq.int indices for reduced knots.
            positions = np.linspace(
                1, len(scaled), _default_knot_count(len(scaled))
            )
            breaks = scaled[positions.astype(int) - 1]
        self.knots = np.r_[np.repeat(0.0, 3), breaks, np.repeat(1.0, 3)]
        basis = BSpline(self.knots, np.eye(len(breaks) + 2), 3)
        self.design = basis(scaled)
        self.weighted_transpose = self.design.T * self.weights
        cross = self.weighted_transpose @ self.design

        # R stats sgram uses 0.3330 in the quadratic term of the integrated
        # piecewise-linear second derivative, instead of the exact 1/3.
        derivatives = basis(breaks, nu=2)
        change = np.diff(derivatives, axis=0)
        midpoint = (derivatives[:-1] + derivatives[1:]) / 2
        widths = np.diff(breaks)
        penalty = (midpoint.T * widths) @ midpoint
        penalty += (0.3330 - 0.25) * ((change.T * widths) @ change)
        # R stats sbart omits the first two and last three basis columns
        # when computing the trace ratio that maps spar to lambda.
        interior = slice(2, -3)
        self.ratio = (
            np.diag(cross)[interior].sum() / np.diag(penalty)[interior].sum()
        )
        self.cross = _banded(cross)
        self.penalty = _banded(penalty)

        # The R leverage calculation evaluates the right boundary just
        # inside the interval, while its fit uses the endpoint itself.
        leverage_order = scaled.copy()
        leverage_order[-1] -= 1e-11
        self.leverage_design = basis(leverage_order)
        self.leverage_target = self.leverage_design.T * self.weights

    def predict(
        self,
        training,
        query,
        spar,
        spar_range,
        *,
        loocv=False,
        diagnostics=None,
    ):
        """Fit with fixed spar, GCV or ordinary leave-one-out CV and predict."""
        means = np.bincount(self.groups, weights=training) / self.weights
        within = np.square(training - means[self.groups]).sum()
        target = self.weighted_transpose @ means

        def solve(parameter, rhs):
            smoothing = self.ratio * (16.0 ** (6 * parameter - 2))
            return solveh_banded(self.cross + smoothing * self.penalty, rhs)

        if spar is None:
            # Ordinary CV uses individual diagonal entries of the hat matrix.
            # Compute them from the inverse normal matrix as in R's sslvrg.
            rhs = np.column_stack(
                (target, np.eye(len(target)) if loocv else self.leverage_target)
            )
            last_coefficients = None
            fitted_spar = None

            def objective(parameter):
                nonlocal last_coefficients, fitted_spar
                result = solve(parameter, rhs)
                last_coefficients = result[:, 0]
                fitted_spar = float(parameter)
                residual = means - self.design @ last_coefficients
                if loocv:
                    # pmp selects spar by ordinary CV on training QCs. Each
                    # residual has its own leverage, as in stats::smooth.spline.
                    basis = self.leverage_design
                    leverage = (
                        np.einsum("ij,ij->i", basis @ result[:, 1:], basis)
                        * self.weights
                    )
                    with np.errstate(
                        divide="ignore", invalid="ignore", over="ignore"
                    ):
                        score = np.dot(
                            self.weights, (residual / (1 - leverage)) ** 2
                        ) / len(means)
                    return score if np.isfinite(score) else np.inf
                leverage = np.einsum(
                    "ij,ji->", self.leverage_design, result[:, 1:]
                )
                rss = within + np.dot(self.weights, residual**2)
                return (rss / self.sample_count) / (
                    1 - leverage / self.sample_count
                ) ** 2

            optimum = minimize_scalar(
                objective,
                bounds=spar_range,
                method="bounded",
                options={"xatol": 1e-4, "maxiter": 500},
            )
            if not optimum.success or not np.isfinite(optimum.fun):
                selector = "LOOCV" if loocv else "GCV"
                raise ValueError(
                    f"The spline {selector} search did not converge."
                )
            # R returns the fit at its last trial, even when the reported
            # spar is from an earlier trial with a better objective value.
            coefficients = last_coefficients
            spar = float(optimum.x)
        else:
            coefficients = solve(spar, target)
            fitted_spar = float(spar)

        if diagnostics is not None:
            diagnostics["fitted_spar"] = fitted_spar
        curve = BSpline(self.knots, coefficients, 3)
        coordinates = (query - self.start) / self.width
        clipped = np.clip(coordinates, 0, 1)
        predicted = curve(clipped) + curve(clipped, nu=1) * (
            coordinates - clipped
        )
        return predicted, spar


class CubicSplineCorrector:
    """Correct drift using a cubic smoothing spline fitted to training QCs."""

    stage_name = "Cubic spline corrected"

    def __init__(
        self,
        *,
        spar=None,
        spar_range=DEFAULT_SPAR_RANGE,
        scope="global",
        implementation="python",
        support_policy=QC_SUPPORT_POLICY,
    ):
        """Configure the spline backend, fitting scope and smoothing range."""
        if implementation not in {"python", "r"}:
            raise ValueError("implementation must be 'python' or 'r'.")
        if scope not in {"global", "batch"}:
            raise ValueError("spline_scope must be 'global' or 'batch'.")
        if spar is not None and not np.isfinite(spar):
            raise ValueError("spline_spar must be finite.")
        if (
            len(spar_range) != 2
            or not np.isfinite(spar_range).all()
            or spar_range[0] >= spar_range[1]
        ):
            raise ValueError(
                "spline_spar_range requires two ascending finite values."
            )
        self.spar = spar
        self.spar_range = tuple(spar_range)
        self.scope = scope
        self.implementation = implementation
        self.support_policy = spline_training_policy(support_policy)
        self.provenance = {
            "implementation": "python",
            "method": CUBIC_SPLINE,
            "package": "scipy",
            "package_version": scipy.__version__,
            "function": "BSpline / solveh_banded / bounded GCV",
            "reference_package": "notame",
            "reference_package_version": "1.4.0",
            "reference_function": "notame:::.calc_cubic_spline",
            "reference_commit": NOTAME_COMMIT,
            "parameters": {
                "scope": self.scope,
                "injection_order": "observed numeric coordinates",
                "spar": self.spar,
                "spar_range": list(self.spar_range),
                "selection": "GCV" if self.spar is None else "fixed",
                "all_knots": True,
                "center": "mean log intensity of observed training QCs",
                "boundary": "linear extrapolation on the log scale",
                "blank_policy": "passthrough",
                "input_policy": (
                    "only finite positive intensities fit or receive correction"
                ),
                "validation": (
                    "shared held-out QC folds, refitting spline and center"
                ),
            },
        }
        self.diagnostics = {}
        if implementation == "r":
            from ..r_backend import require_r_functions

            package = require_r_functions({"notame": (".calc_cubic_spline",)})[
                "packages"
            ]["notame"]
            self.provenance.update(
                implementation="r",
                package="notame",
                package_version=package["version"],
                package_path=package["path"],
                function="notame:::.calc_cubic_spline",
            )

    def _correct_with_r(
        self,
        logged,
        order,
        training,
        positions,
        result,
        batch,
        feature_ids,
        records,
    ):
        from ..r_backend import run_r_function

        active_rows = []
        run_records = []
        for row in np.flatnonzero(positions.any(axis=1)):
            qc_orders = order[training & np.isfinite(logged[row])]
            record = {
                "feature": str(feature_ids[row]),
                "scope": str(batch),
                "training_qcs": len(qc_orders),
            }
            records.append(record)
            try:
                _training_order_groups(qc_orders, self.support_policy)
            except ValueError as exc:
                result[row, positions[row]] = np.nan
                record.update(status="fit_failed", error=str(exc))
                continue
            active_rows.append(row)
            run_records.append(record)
        if not active_rows:
            return
        # Only training QCs determine the smoother and log center. Original
        # target values enter the upstream worker solely to apply the
        # correction.
        columns = training | positions.any(axis=0)
        frame = pd.DataFrame(logged[np.ix_(active_rows, columns)])
        output, provenance = run_r_function(
            frame,
            method=CUBIC_SPLINE,
            package="notame",
            function="notame:::.calc_cubic_spline",
            code=_R_SPLINE,
            parameters=dict(
                order=order[columns].tolist(),
                training_qc=training[columns].tolist(),
                spar=self.spar,
                spar_lower=self.spar_range[0],
                spar_upper=self.spar_range[1],
            ),
            allow_all_missing_input=True,
            allow_missing=True,
            defer_output_domain=True,
        )
        self.provenance.update(
            {
                k: provenance[k]
                for k in ("r_version", "rpy2_version", "package_source")
            }
        )
        errors = provenance["diagnostics"]["errors"]
        for row, record, corrected, error in zip(
            active_rows, run_records, output.to_numpy(), errors, strict=True
        ):
            targets = positions[row]
            corrected = corrected[targets[columns]].copy()
            invalid = ~np.isfinite(corrected) | (corrected <= 0)
            corrected[invalid] = np.nan
            result[row, targets] = corrected
            if error:
                record.update(status="fit_failed", error=error)
            else:
                record.update(
                    status="ok",
                    spar=self.spar,
                    invalid_prediction_count=int(invalid.sum()),
                )

    def fit_transform(
        self,
        intensity_df,
        batch_array,
        qc_mask,
        order_array,
        *,
        blank_mask=None,
        fold_ids=None,
        plan=None,
    ):
        """Apply exp(log(raw) + training-QC log mean − fitted drift)."""
        require_raw_correction_scale(intensity_df, context=CUBIC_SPLINE)
        values = intensity_df.to_numpy(dtype=float)
        observed = np.isfinite(values) & (values > 0)
        logged = np.full(values.shape, np.nan)
        np.log(values, where=observed, out=logged)
        order = np.asarray(order_array, dtype=float)
        batches = np.asarray(batch_array)
        if order.shape != (values.shape[1],) or not np.isfinite(order).all():
            raise ValueError(
                "Cubic spline correction requires finite aligned injection "
                "orders."
            )
        if batches.shape != order.shape or pd.isna(batches).any():
            raise ValueError(
                "Cubic spline correction requires aligned Batch labels."
            )
        fit_batches = spline_fitting_batches(batches, order, self.scope)
        if plan is not None:
            self.support_policy = spline_training_policy(plan.support_policy)
        if plan is None:
            support = build_feature_batch_qc_support(
                intensity_df,
                fit_batches,
                qc_mask,
                order,
                blank_mask=blank_mask,
                fold_ids=fold_ids,
                support_policy=self.support_policy,
            )
            plan = CorrectionFoldPlan.from_arrays(
                qc_mask,
                fold_ids,
                blank_mask,
                intensity_df.columns,
                full_support_mask=support["full_eligible"][
                    list(fit_batches)
                ].to_numpy(),
                oof_support_mask=support["oof_eligible"][
                    list(fit_batches)
                ].to_numpy(),
                support_policy=self.support_policy,
            )

        execution = {}
        fits = {}
        self.diagnostics = {"execution": execution, "fits": fits}

        @lru_cache(maxsize=32)
        def design(training_orders):
            return _SplineDesign(np.array(training_orders), self.support_policy)

        def correct(context):
            result = values.copy()
            support = (
                plan.full_support_mask
                if context.is_full
                else plan.oof_support_mask
            )
            fit_label = "full" if context.is_full else f"fold_{context.fold_id}"
            records = fits[fit_label] = []
            for batch in pd.unique(fit_batches):
                in_batch = fit_batches == batch
                train_in_batch = in_batch & context.training_qc
                query = in_batch & (
                    ~plan.blank_mask if context.is_full else context.held_out
                )
                if not query.any():
                    continue
                if self.implementation == "r":
                    positions = observed & query
                    if support is not None:
                        positions &= support
                    self._correct_with_r(
                        logged,
                        order,
                        train_in_batch,
                        positions,
                        result,
                        batch,
                        intensity_df.index,
                        records,
                    )
                    continue
                for row in range(len(values)):
                    positions = query & observed[row]
                    if support is not None:
                        positions &= support[row]
                    if not positions.any():
                        continue
                    training = train_in_batch & observed[row]
                    log_train = logged[row, training]
                    record = {
                        "feature": str(intensity_df.index[row]),
                        "scope": str(batch),
                        "training_qcs": int(training.sum()),
                    }
                    try:
                        spline = design(tuple(order[training]))
                        drift, spar = spline.predict(
                            log_train,
                            order[positions],
                            self.spar,
                            self.spar_range,
                        )
                        with np.errstate(
                            over="ignore", under="ignore", invalid="ignore"
                        ):
                            corrected = np.exp(
                                logged[row, positions]
                                + log_train.mean()
                                - drift
                            )
                        invalid = ~np.isfinite(corrected) | (corrected <= 0)
                        corrected[invalid] = np.nan
                        result[row, positions] = corrected
                        record.update(
                            status="ok",
                            spar=spar,
                            invalid_prediction_count=int(invalid.sum()),
                        )
                    except (ValueError, OverflowError, LinAlgError) as exc:
                        result[row, positions] = np.nan
                        record.update(status="fit_failed", error=str(exc))
                    records.append(record)
            return {self.stage_name: result}

        return run_correction_validation(
            intensity_df, correct, plan=plan, diagnostics=execution
        )
