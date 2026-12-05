"""Самостоятельные реализации. Обучение и предсказание используют NumPy."""

from dataclasses import dataclass

import numpy as np


class KNN:
    """Евклидово расстояние, голосование или среднее по k соседям."""

    def __init__(self, classification, k=5, weights="uniform"):
        self.classification = classification
        self.k = k
        self.weights = weights

    def fit(self, X, y):
        self.X = np.asarray(X, dtype=np.float64, order="C")
        self.y = np.asarray(y)
        if not 1 <= self.k <= len(self.y):
            raise ValueError("k должно лежать между 1 и размером train")
        self.norms = np.einsum("ij,ij->i", self.X, self.X)
        return self

    def _values(self, X):
        X = np.asarray(X, dtype=np.float64, order="C")
        scores = []
        # Блоки ограничивают память матрицы расстояний.
        for start in range(0, len(X), 96):
            chunk = X[start:start + 96]
            distances = chunk @ self.X.T
            distances *= -2
            distances += np.einsum("ij,ij->i", chunk, chunk)[:, None]
            distances += self.norms
            np.maximum(distances, 0, out=distances)
            nearest = np.argpartition(distances, self.k - 1, axis=1)[:, :self.k]
            values = self.y[nearest]
            if self.weights == "distance":
                squared = np.take_along_axis(distances, nearest, axis=1)
                exact = squared <= 1e-12
                weights = 1 / np.sqrt(np.maximum(squared, 1e-12))
                weights = np.where(exact.any(axis=1, keepdims=True), exact, weights)
                scores.append((values * weights).sum(axis=1) / weights.sum(axis=1))
            else:
                scores.append(values.mean(axis=1))
        return np.concatenate(scores)

    def predict(self, X):
        values = self._values(X)
        return (values > 0.5).astype(int) if self.classification else values

    def predict_proba(self, X):
        positive = self._values(X)
        return np.column_stack((1 - positive, positive))


def sigmoid(x):
    return np.exp(-np.logaddexp(0, -x))


class LinearRegression:
    """МНК через SVD, ridge через добавление sqrt(alpha) * I к системе."""

    def __init__(self, alpha=0):
        self.alpha = alpha

    def fit(self, X, y):
        center = X.mean(axis=0)
        design = X - center
        response = y - y.mean()
        if self.alpha:
            design = np.vstack((design, np.sqrt(self.alpha) * np.eye(X.shape[1])))
            response = np.concatenate((response, np.zeros(X.shape[1])))
        self.weights = np.linalg.lstsq(design, response, rcond=None)[0]
        self.intercept = y.mean() - center @ self.weights
        return self

    def predict(self, X):
        return X @ self.weights + self.intercept


class LogisticRegression:
    """Метод Ньютона для log-loss с L2-штрафом и поиском шага."""

    def __init__(self, C=1, balanced=False):
        self.C = C
        self.balanced = balanced

    def fit(self, X, y):
        design = np.column_stack((X, np.ones(len(X))))
        scale = np.linalg.norm(design, axis=0)
        scale[scale == 0] = 1
        design /= scale
        weights = np.ones(len(y))
        if self.balanced:
            weights = len(y) / (2 * np.bincount(y)[y])
        penalty = 1 / (self.C * scale**2)
        penalty[-1] = 0
        coef = np.zeros(design.shape[1])

        def loss(candidate):
            logits = design @ candidate
            data_loss = np.sum(weights * np.logaddexp(0, (1 - 2 * y) * logits))
            return data_loss + 0.5 * (penalty * candidate**2).sum()

        for _ in range(100):
            probability = sigmoid(design @ coef)
            gradient = design.T @ (weights * (probability - y)) + penalty * coef
            curvature = weights * probability * (1 - probability)
            hessian = design.T @ (curvature[:, None] * design) + np.diag(penalty)
            delta = np.linalg.solve(hessian, gradient)
            if np.linalg.norm(delta / scale, ord=np.inf) < 1e-9:
                break
            previous = loss(coef)
            step = 1.0
            while step > 1e-8 and loss(coef - step * delta) > previous:
                step *= 0.5
            coef -= step * delta
        self.coef = coef / scale
        return self

    def predict_proba(self, X):
        positive = sigmoid(X @ self.coef[:-1] + self.coef[-1])
        return np.column_stack((1 - positive, positive))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


class QuantileBins:
    """Фиксированные пороги для непрерывных признаков и точные для дискретных."""

    def __init__(self, max_bins=32):
        self.max_bins = max_bins

    def fit(self, X):
        quantiles = np.linspace(0, 1, self.max_bins + 1)[1:-1]
        proposed = np.quantile(X, quantiles, axis=0, method="inverted_cdf")
        self.thresholds = []
        for feature, column in enumerate(X.T):
            values = np.unique(column)
            if len(values) <= self.max_bins:
                thresholds = values[:-1]
            else:
                thresholds = np.unique(proposed[:, feature])
                thresholds = thresholds[thresholds < values[-1]]
            self.thresholds.append(thresholds)
        return self

    def transform(self, X):
        encoded = np.empty(X.shape, dtype=np.uint8)
        for feature, thresholds in enumerate(self.thresholds):
            encoded[:, feature] = np.searchsorted(thresholds, X[:, feature], side="left")
        return encoded


@dataclass
class Node:
    value: float
    feature: int = -1
    split: int = -1
    left: "Node | None" = None
    right: "Node | None" = None


class HistogramTree:
    """CART по бинам. Для бинарных меток минимум SSE эквивалентен минимуму Gini."""

    def __init__(self, max_depth, min_leaf, bins, rng, feature_count=None):
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.bins = bins
        self.rng = rng
        self.feature_count = feature_count

    def fit(self, X, y, indices=None):
        all_features = np.arange(X.shape[1])

        def grow(rows, depth):
            values = y[rows]
            node = Node(float(values.mean()))
            if depth >= self.max_depth or len(rows) < 2 * self.min_leaf:
                return node
            if np.all(values == values[0]):
                return node

            features = all_features
            if self.feature_count is not None and self.feature_count < len(features):
                features = self.rng.choice(all_features, self.feature_count, replace=False)

            # Счётчики и суммы y для всех порогов за один проход по бинам.
            codes = X[np.ix_(rows, features)].T + self.bins * np.arange(len(features))[:, None]
            counts = np.bincount(codes.ravel(), minlength=len(features) * self.bins)
            sums = np.bincount(codes.ravel(), np.tile(values, len(features)), minlength=counts.size)
            left_count = counts.reshape(-1, self.bins).cumsum(axis=1)
            left_sum = sums.reshape(-1, self.bins).cumsum(axis=1)
            right_count = len(rows) - left_count
            total = values.sum()
            gain = (left_sum**2 / np.maximum(left_count, 1)
                    + (total - left_sum)**2 / np.maximum(right_count, 1)
                    - total**2 / len(rows))
            gain[(left_count < self.min_leaf) | (right_count < self.min_leaf)] = -np.inf
            feature_index, split = np.unravel_index(gain.argmax(), gain.shape)
            if gain[feature_index, split] <= 1e-10:
                return node
            node.feature = int(features[feature_index])
            node.split = int(split)
            mask = X[rows, node.feature] <= node.split
            node.left = grow(rows[mask], depth + 1)
            node.right = grow(rows[~mask], depth + 1)
            return node

        self.root = grow(np.arange(len(y)) if indices is None else indices, 0)
        return self

    def predict(self, X):
        result = np.empty(len(X))

        def fill(node, rows):
            if node.feature == -1:
                result[rows] = node.value
                return
            mask = X[rows, node.feature] <= node.split
            fill(node.left, rows[mask])
            fill(node.right, rows[~mask])

        fill(self.root, np.arange(len(X)))
        return result

    def update_newton_leaves(self, X, residual, curvature):
        def update(node, rows):
            if node.feature == -1:
                node.value = residual[rows].sum() / max(curvature[rows].sum(), 1e-12)
                return
            mask = X[rows, node.feature] <= node.split
            update(node.left, rows[mask])
            update(node.right, rows[~mask])

        update(self.root, np.arange(len(X)))


class Trees:
    """Одиночное дерево, bootstrap-лес или последовательный бустинг."""

    def __init__(self, classification, mode, depth, min_leaf, trees=1,
                 max_features=None, rate=0.1, max_bins=32, seed=42):
        self.classification = classification
        self.mode = mode
        self.depth = depth
        self.min_leaf = min_leaf
        self.trees = trees
        self.max_features = max_features
        self.rate = rate
        self.max_bins = max_bins
        self.seed = seed

    def fit(self, X, y):
        self.encoder = QuantileBins(self.max_bins).fit(X)
        data = self.encoder.transform(X)
        rng = np.random.default_rng(self.seed)
        feature_count = None
        if self.max_features == "sqrt":
            feature_count = max(1, int(np.sqrt(X.shape[1])))
        elif isinstance(self.max_features, float):
            feature_count = max(1, int(self.max_features * X.shape[1]))
        self.estimators = []
        self.initial = float(y.mean())
        if self.mode == "boost" and self.classification:
            prior = np.clip(self.initial, 1e-12, 1 - 1e-12)
            self.initial = np.log(prior / (1 - prior))
        raw = np.full(len(y), self.initial)

        for _ in range(self.trees):
            tree = HistogramTree(self.depth, self.min_leaf, self.max_bins, rng, feature_count)
            if self.mode == "boost":
                prediction = sigmoid(raw) if self.classification else raw
                residual = y - prediction
                tree.fit(data, residual)
                if self.classification:
                    tree.update_newton_leaves(data, residual, prediction * (1 - prediction))
                raw += self.rate * tree.predict(data)
            else:
                rows = rng.integers(len(y), size=len(y)) if self.mode == "forest" else None
                tree.fit(data, y, rows)
            self.estimators.append(tree)
        return self

    def _values(self, X):
        data = self.encoder.transform(X)
        votes = np.sum([tree.predict(data) for tree in self.estimators], axis=0)
        if self.mode == "boost":
            raw = self.initial + self.rate * votes
            return sigmoid(raw) if self.classification else raw
        return votes / len(self.estimators)

    def predict_proba(self, X):
        positive = self._values(X)
        return np.column_stack((1 - positive, positive))

    def predict(self, X):
        values = self._values(X)
        return (values > 0.5).astype(int) if self.classification else values
