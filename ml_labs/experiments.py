"""Одинаковые разбиения, метрики и конвейер для обеих реализаций."""

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn import ensemble, linear_model, metrics, neighbors, preprocessing, tree
from threadpoolctl import threadpool_limits

from . import models
from .data import SEED

LABS = {
    1: "k ближайших соседей",
    2: "Логистическая и линейная регрессия",
    3: "Решающее дерево",
    4: "Случайный лес",
    5: "Градиентный бустинг",
}
VARIANTS = ["sklearn / базовый", "sklearn / по CV", "NumPy / базовый", "NumPy / по CV"]


@dataclass
class Candidate:
    name: str
    settings: dict = field(default_factory=dict)
    scale: bool = False
    compact: bool = False
    log_target: bool = False


def candidates(lab, classification):
    base = Candidate("Базовый")
    if lab == 1:
        choices = [
            Candidate("Стандартизация", scale=True),
            Candidate("Стандартизация, k=15, веса по расстоянию",
                      {"k": 15, "weights": "distance"}, scale=True),
        ]
        if not classification:
            choices.append(Candidate("Признаки 1–62, стандартизация, k=25",
                                     {"k": 25}, scale=True, compact=True))
    elif lab == 2 and classification:
        choices = [
            Candidate("Стандартизация", scale=True),
            Candidate("Стандартизация, C=0.1", {"C": 0.1}, scale=True),
            Candidate("Стандартизация, баланс классов", {"balanced": True}, scale=True),
        ]
    elif lab == 2:
        choices = [
            Candidate("Стандартизация и Ridge", {"alpha": 10}, scale=True),
            Candidate("Ridge на log1p(y)", {"alpha": 10}, scale=True, log_target=True),
            Candidate("Ridge, признак динамики комментариев", {"alpha": 100},
                      scale=True, compact=True),
        ]
    elif lab == 3:
        choices = [
            Candidate("Меньшая глубина", {"depth": 4}),
            Candidate("Увеличенный минимум объектов в листе", {"min_leaf": 15 if classification else 40}),
            Candidate("Оба ограничения", {"depth": 4, "min_leaf": 15 if classification else 40}),
        ]
    elif lab == 4:
        choices = [
            Candidate("Увеличенный минимум объектов в листе", {"min_leaf": 8 if classification else 20}),
            Candidate("Больше признаков на разбиение", {"max_features": 0.75}),
            Candidate("Больше деревьев, увеличенный лист", {"trees": 48, "min_leaf": 5 if classification else 12}),
        ]
    else:
        choices = [
            Candidate("Меньший шаг и больше итераций", {"rate": 0.05, "trees": 36}),
            Candidate("Деревья глубины 3", {"depth": 3}),
            Candidate("Деревья глубины 3, увеличенный лист",
                      {"depth": 3, "min_leaf": 10 if classification else 40}),
        ]
    return [base, *choices]


def make_model(lab, classification, candidate, homemade):
    settings = candidate.settings
    if lab == 1:
        k, weights = settings.get("k", 5), settings.get("weights", "uniform")
        if homemade:
            return models.KNN(classification, k, weights)
        cls = neighbors.KNeighborsClassifier if classification else neighbors.KNeighborsRegressor
        return cls(n_neighbors=k, weights=weights, algorithm="brute")
    if lab == 2:
        if classification:
            C, balanced = settings.get("C", 1), settings.get("balanced", False)
            if homemade:
                return models.LogisticRegression(C, balanced)
            return linear_model.LogisticRegression(C=C, class_weight="balanced" if balanced else None,
                                                   solver="newton-cholesky", max_iter=500, tol=1e-10)
        alpha = settings.get("alpha", 0)
        if homemade:
            return models.LinearRegression(alpha)
        return linear_model.Ridge(alpha=alpha) if alpha else linear_model.LinearRegression()

    depth = settings.get("depth", {3: 8, 4: 8, 5: 2}[lab])
    min_leaf = settings.get("min_leaf", 1 if lab == 3 else 3)
    count = settings.get("trees", {3: 1, 4: 24, 5: 20}[lab])
    max_features = settings.get("max_features", "sqrt" if lab == 4 else None)
    rate = settings.get("rate", 0.1)
    if homemade:
        mode = {3: "tree", 4: "forest", 5: "boost"}[lab]
        return models.Trees(classification, mode, depth, min_leaf, count, max_features, rate, seed=SEED)
    common = dict(max_depth=depth, min_samples_leaf=min_leaf, random_state=SEED)
    if lab == 3:
        cls = tree.DecisionTreeClassifier if classification else tree.DecisionTreeRegressor
        return cls(**common)
    if lab == 4:
        cls = ensemble.RandomForestClassifier if classification else ensemble.RandomForestRegressor
        return cls(n_estimators=count, max_features=max_features, n_jobs=4, **common)
    cls = ensemble.GradientBoostingClassifier if classification else ensemble.GradientBoostingRegressor
    return cls(n_estimators=count, learning_rate=rate, **common)


def features(frame, lab, candidate):
    if not candidate.compact:
        return frame.to_numpy(dtype=np.float64)
    if lab == 1:
        return frame.loc[:, 1:62].to_numpy(dtype=np.float64)
    # Изменение интенсивности: стабилизируем диапазон и взаимодействуем с возрастом.
    recent = np.log1p(frame[52].to_numpy())
    age = np.log1p(frame[61].clip(lower=0).to_numpy())
    return np.column_stack((frame.to_numpy(dtype=np.float64), recent, recent / (1 + age)))


def train_predict(lab, classification, candidate, homemade, X_train, y_train, X_test):
    fit_x = features(X_train, lab, candidate)
    test_x = features(X_test, lab, candidate)
    if candidate.scale:
        scaler = preprocessing.StandardScaler()
        fit_x = scaler.fit_transform(fit_x)
        test_x = scaler.transform(test_x)

    fit_y = np.log1p(y_train) if candidate.log_target else y_train
    model = make_model(lab, classification, candidate, homemade)
    with threadpool_limits(limits=4):
        start = perf_counter()
        model.fit(fit_x, fit_y)
        fit_seconds = perf_counter() - start
        start = perf_counter()
        if classification:
            scores = model.predict_proba(test_x)[:, 1]
            return (scores > 0.5).astype(int), scores, fit_seconds, perf_counter() - start
        prediction = model.predict(test_x)
    if candidate.log_target:
        prediction = np.expm1(prediction)
    return np.maximum(prediction, 0), None, fit_seconds, perf_counter() - start


def quality(y, prediction, score=None):
    if score is not None:
        return {
            "ROC-AUC": metrics.roc_auc_score(y, score),
            "PR-AUC (AP)": metrics.average_precision_score(y, score),
            "F1": metrics.f1_score(y, prediction, zero_division=0),
            "Balanced accuracy": metrics.balanced_accuracy_score(y, prediction),
            "Recall": metrics.recall_score(y, prediction, zero_division=0),
        }
    return {
        "MAE": metrics.mean_absolute_error(y, prediction),
        "RMSE": metrics.root_mean_squared_error(y, prediction),
        "R²": metrics.r2_score(y, prediction),
    }


def select(lab, data):
    """Сравниваем гипотезы только на внутренних фолдах sklearn."""
    metric = "ROC-AUC" if data.classification else "MAE"
    options = candidates(lab, data.classification)
    rows = []
    for option in options:
        fold_scores = []
        for train, validation in data.folds:
            prediction, score, *_ = train_predict(lab, data.classification, option, False,
                                                  data.X_train.iloc[train], data.y_train[train],
                                                  data.X_train.iloc[validation])
            fold_scores.append(quality(data.y_train[validation], prediction, score)[metric])
        rows.append({"Гипотеза": option.name, f"CV {metric}": np.mean(fold_scores),
                     "SD": np.std(fold_scores),
                     **{f"Фолд {i}": score for i, score in enumerate(fold_scores, start=1)}})
    table = pd.DataFrame(rows)
    # Выбор среди модификаций. Если базовый лучше на CV, показываем это явно.
    modified = table.iloc[1:][f"CV {metric}"]
    winner = modified.idxmax() if data.classification else modified.idxmin()
    return options[0], options[winner], table


def evaluate(lab, data, base, tuned):
    """Обучаем четыре варианта на полном train и считаем метрики на holdout."""
    rows, predictions = [], {}
    for variant, (option, homemade) in zip(VARIANTS, [(base, False), (tuned, False),
                                                     (base, True), (tuned, True)], strict=True):
        prediction, score, fit, predict = train_predict(lab, data.classification, option, homemade,
                                                        data.X_train, data.y_train, data.X_test)
        rows.append({"Лабораторная": lab, "Данные": data.name, "Вариант": variant,
                     "Гипотеза": option.name, **quality(data.y_test, prediction, score),
                     "fit, с": fit, "predict, с": predict})
        predictions[variant] = (prediction, score)
    return pd.DataFrame(rows), predictions
