"""Граф дорожной сети: узлы – датчики, веса рёбер – близость по дорогам."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DISTANCES = {"metr-la": "distances_la_2012.csv", "pems-bay": "distances_bay_2017.csv"}


def locations(root, name: str) -> pd.DataFrame:
    folder = Path(root) / "sensor_graph"
    if name == "metr-la":
        df = pd.read_csv(folder / "graph_sensor_locations.csv", dtype={"sensor_id": str})
    else:
        df = pd.read_csv(folder / "graph_sensor_locations_bay.csv", header=None,
                         names=["sensor_id", "latitude", "longitude"], dtype={"sensor_id": str})
    return df.set_index("sensor_id")[["latitude", "longitude"]].loc[sensor_ids(root, name)]


def sensor_ids(root, name: str) -> list[str]:
    folder = Path(root) / "sensor_graph"
    if name == "metr-la":
        return (folder / "graph_sensor_ids.txt").read_text().strip().split(",")
    return pd.read_csv(folder / "graph_sensor_locations_bay.csv", header=None, dtype={0: str})[0].tolist()


def adjacency(root, name: str, threshold: float = 0.1) -> np.ndarray:
    """Гауссово ядро W_ij = exp(-(d_ij / sigma)^2); веса меньше порога обнуляются."""
    ids = sensor_ids(root, name)
    pos = {s: i for i, s in enumerate(ids)}
    df = pd.read_csv(Path(root) / "sensor_graph" / DISTANCES[name], header=0 if name == "metr-la" else None)
    df.columns = ["from", "to", "cost"]
    a, b = df["from"].astype(str).map(pos), df["to"].astype(str).map(pos)
    ok = (a.notna() & b.notna()).values
    dist = np.full((len(ids), len(ids)), np.inf)
    dist[a[ok].astype(int), b[ok].astype(int)] = df["cost"].values[ok]
    sigma = dist[np.isfinite(dist)].std()
    w = np.exp(-((dist / sigma) ** 2))
    w[w < threshold] = 0.0
    return w.astype(np.float32)


def transition(w: np.ndarray) -> np.ndarray:
    """Матрица переходов D^-1 W (строки в сумме дают 1)."""
    d = w.sum(1, keepdims=True)
    return np.divide(w, d, out=np.zeros_like(w), where=d > 0)


def summary(w: np.ndarray) -> dict:
    off = (w > 0) & ~np.eye(len(w), dtype=bool)
    n = len(w)
    return {"nodes": n, "edges": int(off.sum()), "density": float(off.sum() / (n * (n - 1))),
            "mean_out_degree": float(off.sum(1).mean()), "max_out_degree": int(off.sum(1).max()),
            "isolated": int(((off.sum(0) + off.sum(1)) == 0).sum())}
