"""Рисунки: граф датчиков; для обученной модели – прогноз на сутки и ошибка по датчикам."""
import argparse
from pathlib import Path

import _path  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import LineCollection

from trafficgnn.data import FILES, HISTORY, Windows
from trafficgnn.engine import evaluate, load_run, pick_device
from trafficgnn.graph import adjacency, locations
from torch.utils.data import DataLoader


def draw_graph(ax, loc, w, **kw):
    xy = loc[["longitude", "latitude"]].values
    i, j = np.nonzero(w * (1 - np.eye(len(w))))
    ax.add_collection(LineCollection(np.stack([xy[i], xy[j]], 1), colors="#9AA5B1", linewidths=0.6, zorder=1))
    points = ax.scatter(*xy.T, s=22, zorder=2, **kw)
    ax.set_aspect(1 / np.cos(np.deg2rad(xy[:, 1].mean())))
    ax.set_xlabel("Долгота")
    ax.set_ylabel("Широта")
    return points


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="data")
    ap.add_argument("--name", choices=FILES, default="metr-la")
    ap.add_argument("--checkpoint", help="если не указан, рисуется только граф")
    ap.add_argument("--sensor", type=int, default=0, help="номер датчика для графика прогноза")
    a = ap.parse_args()
    out = Path("results/figures")
    out.mkdir(parents=True, exist_ok=True)
    if not a.checkpoint:
        fig, ax = plt.subplots(figsize=(8, 7))
        draw_graph(ax, locations(a.root, a.name), adjacency(a.root, a.name), color="#1F6F8B")
        fig.savefig(out / f"graph_{a.name}.png", dpi=150, bbox_inches="tight")
        print("Сохранено:", out / f"graph_{a.name}.png")
        return

    device = pick_device()
    model, data, run = load_run(a.checkpoint, device)
    tag, d = Path(a.checkpoint).parent.name, run["data"]
    s0, stop = data.bounds["test"]
    n = min(288, stop - s0)
    x = torch.stack([Windows(data, "test")[i][0] for i in range(n)])
    with torch.no_grad():
        pred = torch.cat([model(b.to(device)).cpu() for b in x.split(32)]).numpy() * data.std + data.mean
    fig, ax = plt.subplots(figsize=(11, 4))
    for step, color in ((2, "#1F6F8B"), (11, "#D9822B")):
        t = np.arange(s0, s0 + n) + HISTORY + step
        ax.plot(data.index[t], pred[:, step, a.sensor], color=color, lw=1.4, label=f"прогноз на {(step + 1) * 5} мин")
    t = np.arange(s0 + HISTORY, s0 + n + HISTORY + 11)
    ax.plot(data.index[t], data.speed[t, a.sensor], color="#222222", lw=1, label="измерения")
    ax.set_ylabel("Скорость, миль/ч")
    ax.legend(frameon=False, ncol=3)
    fig.autofmt_xdate()
    fig.savefig(out / f"forecast_{tag}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    acc = evaluate(model, DataLoader(Windows(data, "test"), 64), data.mean, data.std, device)
    mae = np.array([m["mae"] if m["mae"] is not None else np.nan for m in acc.by_sensor()])
    fig, ax = plt.subplots(figsize=(8, 7))
    pts = draw_graph(ax, locations(d["root"], d["name"]), adjacency(d["root"], d["name"], d["threshold"]), c=mae, cmap="viridis")
    fig.colorbar(pts, label="MAE, миль/ч", shrink=0.8)
    fig.savefig(out / f"errors_{tag}.png", dpi=150, bbox_inches="tight")
    print("Рисунки:", out)


if __name__ == "__main__":
    main()
