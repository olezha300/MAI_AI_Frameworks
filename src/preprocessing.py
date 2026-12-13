from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    PolynomialFeatures,
    RobustScaler,
    StandardScaler,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
SEED = 42
TASKS = ("classification", "regression")
CATS = {TASKS[0]: ["sex"], TASKS[1]: ["motor", "screw"]}


def raw(task):
    if task == "classification":
        cols = "age sex bilirubin direct_bilirubin alkphos ALT AST protein albumin AG target"
        data = pd.read_csv(
            DATA_DIR / "ilpd/ilpd.csv",
            header=None,
            names=cols.split(),
        )
        assert data.target.value_counts().to_dict() == {1: 416, 2: 167}
        data["target"] = data.target.map({1: 1, 2: 0})
    else:
        data = pd.read_csv(
            DATA_DIR / "servo/servo.data",
            header=None,
            names=["motor", "screw", "pgain", "vgain", "target"],
        )
        assert data.shape == (167, 5)
    return data


def split(task):
    data = raw(task).drop_duplicates()
    X, y = data.drop(columns="target"), data.target
    assert not X.duplicated().any()
    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=SEED,
        stratify=y if task == "classification" else None,
    )


def transform(task, X, scale=None, degree=1):
    steps = [SimpleImputer(strategy="median")]
    if degree == 2:
        steps.append(PolynomialFeatures(2, include_bias=False))
    if scale:
        steps.append(StandardScaler() if scale == "standard" else RobustScaler())
    cats = CATS[task]
    # Два пола кодируем одним столбцом
    # Для Servo сохраняем симметрию расстояний
    return ColumnTransformer(
        [
            ("numbers", make_pipeline(*steps), X.columns.difference(cats).tolist()),
            (
                "categories",
                OneHotEncoder(
                    drop="if_binary", handle_unknown="ignore", sparse_output=False
                ),
                cats,
            ),
        ]
    )
