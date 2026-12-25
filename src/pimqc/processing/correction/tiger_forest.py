"""Compiled bootstrap CART ensemble for TIGER's small QC training matrices.

Bootstrap duplicates remain explicit, so node-size stopping counts bootstrap
observations as in randomForest. The NumPy/Numba random stream is independent
of the R random stream.
"""

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def predict_forest(training, response, query, mtry, nodesize, trees, seed):
    """Fit squared-error bootstrap trees and average their query predictions."""
    np.random.seed(seed)
    n_samples, n_features = training.shape
    prediction = np.zeros(len(query))
    max_nodes = 2 * n_samples + 1
    for _ in range(trees):
        positions = np.random.randint(0, n_samples, n_samples)
        starts = np.zeros(max_nodes, dtype=np.int64)
        ends = np.zeros(max_nodes, dtype=np.int64)
        left = np.full(max_nodes, -1, dtype=np.int64)
        right = np.full(max_nodes, -1, dtype=np.int64)
        features = np.full(max_nodes, -1, dtype=np.int64)
        thresholds = np.zeros(max_nodes)
        means = np.zeros(max_nodes)
        ends[0] = n_samples
        node_count = 1
        node = 0
        while node < node_count:
            start, end = starts[node], ends[node]
            ids = positions[start:end].copy()
            count = len(ids)
            total = np.sum(response[ids])
            means[node] = total / count
            if count <= nodesize or count < 2:
                node += 1
                continue
            best_gain = 0.0
            best_feature = -1
            best_threshold = 0.0
            feature_pool = np.arange(n_features)
            for candidate in range(mtry):
                selected = np.random.randint(0, n_features - candidate)
                feature = feature_pool[selected]
                feature_pool[selected] = feature_pool[
                    n_features - candidate - 1
                ]
                sorted_ids = ids[np.argsort(training[ids, feature])]
                left_sum = 0.0
                for split in range(count - 1):
                    left_sum += response[sorted_ids[split]]
                    lower = training[sorted_ids[split], feature]
                    upper = training[sorted_ids[split + 1], feature]
                    if lower >= upper:
                        continue
                    left_count = split + 1
                    right_sum = total - left_sum
                    gain = (
                        left_sum * left_sum / left_count
                        + right_sum * right_sum / (count - left_count)
                        - total * total / count
                    )
                    if gain > best_gain:
                        best_gain = gain
                        best_feature = feature
                        best_threshold = (lower + upper) / 2
            if best_feature >= 0:
                goes_left = training[ids, best_feature] <= best_threshold
                boundary = start + np.sum(goes_left)
                positions[start:boundary] = ids[goes_left]
                positions[boundary:end] = ids[~goes_left]
                features[node] = best_feature
                thresholds[node] = best_threshold
                left[node] = node_count
                right[node] = node_count + 1
                starts[node_count], ends[node_count] = start, boundary
                starts[node_count + 1], ends[node_count + 1] = boundary, end
                node_count += 2
            node += 1
        for row in range(len(query)):
            node = 0
            while features[node] >= 0:
                if query[row, features[node]] <= thresholds[node]:
                    node = left[node]
                else:
                    node = right[node]
            prediction[row] += means[node]
    return prediction / trees
