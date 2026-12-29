"""Чтение METR-LA / PEMS-BAY, очистка, нормализация и временные окна."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .graph import sensor_ids

HISTORY = 12  # 12 шагов по 5 минут = 1 час истории
HORIZON = 12  # прогноз на 1 час вперёд
FILES = {"metr-la": "METR-LA", "pems-bay": "PEMS-BAY"}
START = {"metr-la": "2012-03-01", "pems-bay": "2017-01-01"}


def read_speed(root, name: str) -> pd.DataFrame:
    """Таблица «время × датчик». Поддерживаются .csv (Zenodo) и .h5 (DCRNN)."""
    root = Path(root)
    csv, h5 = root / f"{FILES[name]}.csv", root / f"{name}.h5"
    if h5.exists():
        df = pd.read_hdf(h5)
    elif csv.exists():
        df = pd.read_csv(csv, index_col=0)
    else:
        raise FileNotFoundError(f"Нет файлов {csv} и {h5}. Сначала выполните scripts/download_data.sh")
    df.columns = [str(c).strip() for c in df.columns]
    index = pd.to_datetime(df.index, errors="coerce") if not pd.api.types.is_numeric_dtype(df.index) else None
    if index is None or index.isna().any():
        print(f"Внимание: в файле нет меток времени, принято начало {START[name]} и шаг 5 минут")
        index = pd.date_range(START[name], periods=len(df), freq="5min")
    df.index = index
    ids = sensor_ids(root, name)
    lost = sorted(set(ids) - set(df.columns))
    if lost:
        raise ValueError(f"В данных нет {len(lost)} датчиков из графа, например {lost[:3]}")
    return df[ids].astype(np.float32)  # порядок столбцов совпадает с порядком узлов графа


def split_bounds(n_steps: int, history: int = HISTORY, horizon: int = HORIZON) -> dict:
    """Номера окон train/val/test в отношении 70/10/20 по времени, без перемешивания."""
    n = n_steps - history - horizon + 1
    n_test, n_train = round(n * 0.2), round(n * 0.7)
    return {"train": (0, n_train), "val": (n_train, n - n_test), "test": (n - n_test, n)}


@dataclass
class TrafficData:
    speed: np.ndarray  # исходная скорость (T, N), пропуски = NaN
    inputs: np.ndarray  # (T, N, 2): нормализованная скорость и время суток
    index: pd.DatetimeIndex
    mean: float
    std: float
    bounds: dict

    @property
    def train_steps(self) -> int:
        """Число шагов, наблюдаемых на входе обучающих окон."""
        return self.bounds["train"][1] + HISTORY - 1


def prepare(root, name: str, fill: str = "ffill") -> TrafficData:
    df = read_speed(root, name)
    df = df.mask(df <= 0)  # ноль в этих наборах обозначает отсутствие измерения
    bounds = split_bounds(len(df))
    train = df.values[: bounds["train"][1] + HISTORY - 1]
    mean, std = float(np.nanmean(train)), float(np.nanstd(train))
    if fill == "ffill":  # последнее известное значение не старше часа: будущее не используется
        filled = df.ffill(limit=12).fillna(mean)
    elif fill == "mean":
        filled = df.fillna(mean)
    else:
        raise ValueError(f"Неизвестный способ заполнения {fill!r}")
    tod = np.asarray((df.index - df.index.normalize()) / pd.Timedelta(days=1), dtype=np.float32)
    inputs = np.stack([(filled.values - mean) / std, np.repeat(tod[:, None], df.shape[1], 1)], -1)
    return TrafficData(df.values, inputs.astype(np.float32), df.index, mean, std, bounds)


class Windows(Dataset):
    """x: (HISTORY, N, 2) нормализованные входы; y: (HORIZON, N) скорость, пропуски = NaN."""

    def __init__(self, data: TrafficData, split: str):
        self.x, self.y = torch.from_numpy(data.inputs), torch.from_numpy(data.speed)
        self.start, self.stop = data.bounds[split]

    def __len__(self):
        return self.stop - self.start

    def __getitem__(self, i):
        s = self.start + i
        return self.x[s : s + HISTORY], self.y[s + HISTORY : s + HISTORY + HORIZON]
