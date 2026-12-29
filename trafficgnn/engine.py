"""Общие функции обучения и оценки."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch

from .data import HORIZON, prepare
from .graph import adjacency, sensor_ids, transition
from .metrics import Accumulator
from .models import build_model


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_transitions(d: dict) -> torch.Tensor:
    w = adjacency(d["root"], d["name"], d["threshold"])
    return torch.from_numpy(np.stack([transition(w), transition(w.T)]))


@torch.no_grad()
def evaluate(model, loader, mean, std, device) -> Accumulator:
    model.eval()
    acc = None
    for x, y in loader:
        pred = model(x.to(device)).float().cpu() * std + mean
        acc = acc or Accumulator(HORIZON, y.shape[-1])
        acc.add(pred.numpy(), y.numpy())
    return acc


def load_run(path, device, root=None):
    """Модель, её данные и сохранённые параметры."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    d = dict(ckpt["config"]["data"])
    if root:
        d["root"] = str(root)
    model = build_model(ckpt["config"]["model"], load_transitions(d))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), prepare(d["root"], d["name"], d["fill"]), {**ckpt, "data": d}


def save_result(path, label: str, d: dict, seed, acc: Accumulator):
    ids = sensor_ids(d["root"], d["name"])
    r = {"model": label, "dataset": d["name"], "seed": seed, "test": acc.report(),
         "by_sensor": dict(zip(ids, acc.by_sensor()))}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf-8")
    for h, m in r["test"].items():
        print(f"  {h}: " + ", ".join(f"{k.upper()} {v:.3f}" if v is not None else f"{k.upper()} –" for k, v in m.items()))
    print("Сохранено:", path)
