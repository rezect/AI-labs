"""Загрузка архивов UCI и неизменяемые протоколы оценки."""

from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split

SEED = 42
DATA = Path(__file__).resolve().parents[1] / "data"
SOURCES = {
    "heart.zip": "https://archive.ics.uci.edu/static/public/519/heart+failure+clinical+records.zip",
    "blogfeedback.zip": "https://archive.ics.uci.edu/static/public/304/blogfeedback.zip",
}


@dataclass
class Dataset:
    name: str
    X_train: pd.DataFrame
    y_train: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    folds: list
    test_dates: np.ndarray | None = None

    @property
    def classification(self):
        return self.name == "Heart Failure"


def archive(name):
    """Берём локальный архив. При необходимости скачиваем оригинал UCI."""
    DATA.mkdir(exist_ok=True)
    path = DATA / name
    if not path.exists():
        temporary = path.with_suffix(".download")
        urlretrieve(SOURCES[name], temporary)
        with ZipFile(temporary):
            pass
        temporary.replace(path)
    return ZipFile(path)


def load_heart():
    with archive("heart.zip") as source:
        with source.open("heart_failure_clinical_records_dataset.csv") as file:
            frame = pd.read_csv(file)
    y = frame["DEATH_EVENT"].to_numpy(dtype=int)
    # time измеряется до исхода или конца наблюдения и неизвестно в начале.
    X = frame.drop(columns=["time", "DEATH_EVENT"])
    train, test = train_test_split(np.arange(len(y)), test_size=0.25, stratify=y, random_state=SEED)
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(inner.split(X.iloc[train], y[train]))
    return Dataset("Heart Failure", X.iloc[train], y[train], X.iloc[test], y[test], folds)


def load_blog():
    def read(source, name):
        with source.open(name) as file:
            return pd.read_csv(file, header=None, names=range(1, 282))

    with archive("blogfeedback.zip") as source:
        training = read(source, "blogData_train.csv")
        test_files = sorted(name for name in source.namelist() if name.startswith("blogData_test-"))
        segments = [read(source, name) for name in test_files]
    testing = pd.concat(segments, ignore_index=True)
    dates = np.repeat([name.removeprefix("blogData_test-").removesuffix(".csv")
                       for name in test_files], [len(segment) for segment in segments])
    X_train, y_train = training.iloc[:, :-1], training[281].to_numpy(dtype=float)
    X_test, y_test = testing.iloc[:, :-1], testing[281].to_numpy(dtype=float)
    # Совпадающие векторы признаков остаются в одном фолде. Эти группы
    # не восстанавливают идентификаторы постов или времена измерений.
    groups = pd.util.hash_pandas_object(X_train, index=False).to_numpy()
    folds = list(GroupKFold(n_splits=2, shuffle=True, random_state=SEED).split(X_train, y_train, groups))
    return Dataset("BlogFeedback", X_train, y_train, X_test, y_test, folds, dates)


def datasets():
    return [load_heart(), load_blog()]
