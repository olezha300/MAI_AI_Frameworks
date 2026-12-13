import json

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .decision_tree import Tree
from .ensembles import Boosting, Forest
from .knn import KNN
from .preprocessing import RESULTS, SEED, TASKS, split, transform
from .regression import Regression

MODELS = {
    1: (KNeighborsClassifier, KNeighborsRegressor, KNN),
    2: (LogisticRegression, LinearRegression, Regression),
    3: (DecisionTreeClassifier, DecisionTreeRegressor, Tree),
    4: (RandomForestClassifier, RandomForestRegressor, Forest),
    5: (GradientBoostingClassifier, GradientBoostingRegressor, Boosting),
}
METRICS = {
    "classification": {
        "F1": f1_score,
        "Accuracy": accuracy_score,
        "Balanced Accuracy": balanced_accuracy_score,
    },
    "regression": {
        "RMSE": root_mean_squared_error,
        "MAE": mean_absolute_error,
        "R²": r2_score,
    },
}


def candidates(lab, task):
    if lab == 1:
        base = {"n_neighbors": 5, "weights": "uniform", "scale": None}
        changes = [
            {"scale": "standard"},
            {"n_neighbors": 11},
            {"weights": "distance"},
            {"scale": "standard", "n_neighbors": 11, "weights": "distance"},
        ]
    elif lab == 2:
        base = {"scale": "standard", "degree": 1}
        changes = [{"scale": "robust"}, {"degree": 2}]
        if task == "classification":
            base.update(C=1.0)
            changes.extend([{"C": 0.1}, {"C": 0.1, "degree": 2}])
    elif lab == 3:
        base = {"max_depth": None, "min_samples_leaf": 1, "min_samples_split": 2}
        changes = [
            {"max_depth": 4},
            {"min_samples_leaf": 5},
            {"min_samples_split": 16},
            {"max_depth": 4, "min_samples_leaf": 5},
        ]
    elif lab == 4:
        base = {"n_estimators": 25, "max_depth": None, "max_features": "sqrt"}
        changes = [
            {"n_estimators": 65},
            {"max_depth": 5},
            {"max_features": 6},
            {"n_estimators": 65, "max_depth": 5, "max_features": 6},
        ]
    else:
        base = {"n_estimators": 30, "learning_rate": 0.1, "max_depth": 2}
        changes = [
            {"n_estimators": 70},
            {"learning_rate": 0.05},
            {"max_depth": 3},
            {"n_estimators": 70, "learning_rate": 0.05, "max_depth": 3},
        ]
    return [base] + [base | change for change in changes]


def build(lab, task, X, params, custom):
    options = params.copy()
    prep = transform(task, X, options.pop("scale", None), options.pop("degree", 1))
    if lab >= 3:
        options["random_state"] = SEED
    classifier, regressor, own = MODELS[lab]
    binary = task == "classification"
    if custom:
        model = own(binary, **options)
    else:
        if lab == 2 and binary:
            options.update(max_iter=5000, tol=1e-8)
        model = (classifier if binary else regressor)(**options)
    return prep, model


def tune(lab, task):
    X, _, y, _ = split(task)
    binary = task == "classification"
    cv = (StratifiedKFold if binary else KFold)(5, shuffle=True, random_state=SEED)
    scoring = "f1" if binary else "neg_root_mean_squared_error"
    configs = candidates(lab, task)
    rows = []
    for params in configs:
        pipe = make_pipeline(*build(lab, task, X, params, False))
        scores = cross_val_score(
            pipe, X, y, cv=cv, scoring=scoring, error_score="raise"
        )
        if not binary:
            scores = -scores
        rows.append(
            dict(
                **params,
                mean=scores.mean(),
                std=scores.std(),
                **{f"fold{i + 1}": s for i, s in enumerate(scores)},
            )
        )
    table = pd.DataFrame(rows)
    means = table["mean"].to_numpy()
    # Сравниваем лучшую модификацию с исходной даже при отрицательном результате
    best = 1 + np.argmax(means[1:] if binary else -means[1:])
    table["selected"] = table.index == best
    table.to_csv(RESULTS / f"cv{lab:02}_{task}.csv", index=False)
    print(task, next(iter(METRICS[task])), "изменение относительно строки 0")
    for i in range(1, len(means)):
        print(i, f"{means[i] - means[0]:+.5f}", "← выбрано" if i == best else "")
    return configs[best], table.drop(columns=[f"fold{i}" for i in range(1, 6)])


def evaluate(lab, task, params, implementation, variant):
    X, test, y, truth = split(task)
    prep, model = build(lab, task, X, params, implementation == "custom")
    model.fit(prep.fit_transform(X), y)
    pred = model.predict(prep.transform(test))
    assert pred.shape == truth.shape and np.isfinite(pred).all()
    name = MODELS[lab][TASKS.index(task)].__name__
    rows = [
        {
            "lab": lab,
            "task": task,
            "algorithm": name,
            "implementation": implementation,
            "variant": variant,
            "metric": metric,
            "value": fn(truth, pred),
            "params": json.dumps(params, sort_keys=True),
            "seed": SEED,
        }
        for metric, fn in METRICS[task].items()
    ]
    return rows, model


def summary(records, task):
    df = pd.DataFrame(records)
    return df[df.task == task].pivot(
        index=["implementation", "variant", "lab"], columns="metric", values="value"
    )[list(METRICS[task])]


def read_results(last=5):
    return pd.concat(
        [pd.read_csv(RESULTS / f"lab{i:02}.csv") for i in range(1, last + 1)]
    )
