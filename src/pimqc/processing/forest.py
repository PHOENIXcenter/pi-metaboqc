"""Shared sklearn regression forest for correction and missing-value imputation.

The serial dense path reuses scikit-learn 1.8.0's compiled tree builder.
Other versions, data types and configurations delegate to the public sklearn
estimator, with the fitted estimator recording the selected path.
"""

from numbers import Integral, Real

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils import check_random_state


class FastRandomForestRegressor(RandomForestRegressor):
    """Specialize the sequential, fully grown single-response regression
    case.
    """

    def _eligible(self, X, y, sample_weight):
        return (
            sklearn.__version__ == "1.8.0"
            and type(X) is np.ndarray
            and X.ndim == 2
            and min(X.shape) > 0
            and X.dtype.kind in "fiu"
            and type(y) is np.ndarray
            and y.ndim == 1
            and len(y) == len(X)
            and y.dtype.kind in "fiu"
            and sample_weight is None
            and self.n_jobs == 1
            and self.bootstrap
            and self.max_samples is None
            and self.criterion == "squared_error"
            and self.max_depth is None
            and self.max_leaf_nodes is None
            and self.min_weight_fraction_leaf == 0
            and self.min_impurity_decrease == 0
            and self.ccp_alpha == 0
            and self.monotonic_cst is None
            and not self.warm_start
            and not self.oob_score
            and self.verbose == 0
            and isinstance(self.min_samples_leaf, Integral)
            and isinstance(self.min_samples_split, Integral)
        )

    def fit(self, X, y, sample_weight=None):
        """Fit eligible dense arrays directly and delegate other inputs."""
        self.fast_path_used_ = False
        if not self._eligible(X, y, sample_weight):
            return super().fit(X, y, sample_weight=sample_weight)
        # Conversion and parameter validation are performed once per forest.
        self._validate_params()
        x32 = np.asarray(X, dtype=np.float32)
        y64 = np.ascontiguousarray(y, dtype=np.float64).reshape(-1, 1)
        if not np.isfinite(x32).all() or not np.isfinite(y64).all():
            return super().fit(X, y, sample_weight=sample_weight)

        # Delay private imports until after the version and input gates.
        from sklearn.tree._criterion import MSE
        from sklearn.tree._splitter import BestSplitter
        from sklearn.tree._tree import DepthFirstTreeBuilder, Tree

        n_samples, n_features = x32.shape
        maximum = self.max_features
        if maximum is None:
            mtry = n_features
        elif isinstance(maximum, Integral):
            mtry = int(maximum)
        elif isinstance(maximum, Real):
            mtry = max(1, int(maximum * n_features))
        else:
            feature_count = (
                np.sqrt(n_features)
                if maximum == "sqrt"
                else np.log2(n_features)
            )
            mtry = max(1, int(feature_count))

        min_leaf = int(self.min_samples_leaf)
        min_split = max(int(self.min_samples_split), 2 * min_leaf)
        int_max = np.iinfo(np.int32).max
        self._n_samples = self._n_samples_bootstrap = n_samples
        self.n_features_in_ = n_features
        self.n_outputs_ = 1
        if hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        self._validate_estimator()
        # sklearn draws exactly one positive-range int32 seed per cloned tree.
        seeds = check_random_state(self.random_state).randint(
            int_max, size=self.n_estimators
        )
        trees = []
        n_classes = np.ones(1, dtype=np.intp)
        # Re-seeding the same local MT19937 avoids allocating a new generator
        # twice per tree. sklearn restarts from the tree seed independently
        # for the bootstrap sample and the splitter.
        rng = np.random.RandomState(0)
        for seed in seeds:
            seed = int(seed)
            rng.seed(seed)
            positions = rng.randint(0, n_samples, n_samples, dtype=np.int32)
            counts = np.bincount(positions, minlength=n_samples).astype(
                np.float64
            )
            rng.seed(seed)
            criterion = MSE(1, n_samples)
            splitter = BestSplitter(criterion, mtry, min_leaf, 0.0, rng, None)
            builder = DepthFirstTreeBuilder(
                splitter, min_split, min_leaf, 0.0, int_max, 0.0
            )
            tree = DecisionTreeRegressor(
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=maximum,
                random_state=seed,
            )
            tree.n_features_in_ = n_features
            tree.n_outputs_ = 1
            tree.max_features_ = mtry
            tree.tree_ = Tree(n_features, n_classes, 1)
            builder.build(tree.tree_, x32, y64, counts, None)
            trees.append(tree)
        self.estimators_ = trees
        self.fast_path_used_ = True
        return self

    def predict(self, X):
        """Average tree predictions or delegate to the standard estimator."""
        if (
            not getattr(self, "fast_path_used_", False)
            or type(X) is not np.ndarray
            or X.ndim != 2
            or X.dtype.kind not in "fiu"
        ):
            return super().predict(X)
        x32 = self._validate_X_predict(X)
        if not np.isfinite(x32).all():
            return super().predict(X)
        result = np.zeros(x32.shape[0], dtype=np.float64)
        for estimator in self.estimators_:
            result += estimator.tree_.predict(x32)[:, 0]
        return result / len(self.estimators_)
