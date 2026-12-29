"""Оценка обученной модели на тестовой выборке для 15, 30 и 60 минут."""
import argparse
from pathlib import Path

import _path  # noqa: F401
from torch.utils.data import DataLoader

from trafficgnn.data import Windows
from trafficgnn.engine import evaluate, load_run, pick_device, save_result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--root", help="папка с данными, если отличается от указанной при обучении")
    a = ap.parse_args()
    device = pick_device()
    model, data, run = load_run(a.checkpoint, device, a.root)
    acc = evaluate(model, DataLoader(Windows(data, "test"), run["config"]["train"]["batch_size"]), data.mean, data.std, device)
    save_result(f"results/{Path(a.checkpoint).parent.name}.json", run["label"], run["data"], run["seed"], acc)


if __name__ == "__main__":
    main()
