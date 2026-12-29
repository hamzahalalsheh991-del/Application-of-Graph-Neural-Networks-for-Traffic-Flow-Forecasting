"""Простые прогнозы без обучения: последнее значение и историческое среднее."""
import argparse
import warnings

import _path  # noqa: F401
import numpy as np

from trafficgnn.data import FILES, HISTORY, HORIZON, prepare
from trafficgnn.engine import save_result
from trafficgnn.metrics import Accumulator


def historical_average(data):
    """Среднее по обучающему периоду для того же дня недели и времени суток."""
    slot = data.index.dayofweek.values * 288 + data.index.hour.values * 12 + data.index.minute.values // 5
    n, k = data.train_steps, 7 * 288
    v, ok = np.nan_to_num(data.speed[:n]).astype(np.float64), np.isfinite(data.speed[:n])
    total, count = np.zeros((k, v.shape[1])), np.zeros((k, v.shape[1]))
    np.add.at(total, slot[:n], v)
    np.add.at(count, slot[:n], ok)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # датчик без измерений в обучении
        sensor_mean = np.nan_to_num(np.nanmean(data.speed[:n], 0), nan=data.mean)
    table = np.where(count > 0, total / np.maximum(count, 1), sensor_mean)
    return table[slot]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="data")
    ap.add_argument("--name", choices=FILES, default="metr-la")
    a = ap.parse_args()
    data = prepare(a.root, a.name)
    ha = historical_average(data)
    last = data.inputs[..., 0] * data.std + data.mean
    acc = {m: Accumulator(HORIZON, data.speed.shape[1]) for m in ("naive", "historical_average")}
    for s in range(*data.bounds["test"]):
        t = slice(s + HISTORY, s + HISTORY + HORIZON)
        y = data.speed[t][None]
        acc["naive"].add(np.broadcast_to(last[s + HISTORY - 1], y.shape), y)
        acc["historical_average"].add(ha[t][None], y)
    for m, v in acc.items():
        print(m)
        save_result(f"results/{a.name}_{m}.json", m, {"root": a.root, "name": a.name}, None, v)


if __name__ == "__main__":
    main()
