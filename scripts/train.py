"""Обучение модели. Лучшая эпоха выбирается по MAE на валидационной выборке."""
import argparse
import csv
import math
import time
from pathlib import Path

import _path  # noqa: F401
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from trafficgnn.data import FILES, Windows, prepare
from trafficgnn.engine import evaluate, load_transitions, pick_device, seed_everything
from trafficgnn.metrics import masked_mae
from trafficgnn.models import build_model


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", choices=FILES, help="набор данных вместо указанного в конфигурации")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="папка запуска, по умолчанию runs/<набор>_<конфигурация>_seed<seed>")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    d, t = cfg["data"], cfg["train"]
    d["name"] = a.name or d["name"]
    label = Path(a.config).stem
    out = Path(a.out or f"runs/{d['name']}_{label}_seed{a.seed}")
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(a.seed)
    device = pick_device()

    data = prepare(d["root"], d["name"], d["fill"])
    train_dl = DataLoader(Windows(data, "train"), t["batch_size"], shuffle=True, drop_last=True)
    val_dl = DataLoader(Windows(data, "val"), t["batch_size"])
    model = build_model(cfg["model"], load_transitions(d)).to(device)
    print(f"{label}, {d['name']}: {sum(p.numel() for p in model.parameters()):,} параметров, {device}")
    opt = torch.optim.Adam(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])

    best, best_epoch = math.inf, 0
    with open(out / "history.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "train_mae", "val_mae", "val_rmse", "seconds"])
        for epoch in range(1, t["epochs"] + 1):
            model.train()
            start, total = time.time(), 0.0
            for x, y in tqdm(train_dl, desc=f"эпоха {epoch}", leave=False):
                pred = model(x.to(device)) * data.std + data.mean  # ошибка сразу в милях в час
                loss = masked_mae(pred, y.to(device))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                total += loss.item()
            m = evaluate(model, val_dl, data.mean, data.std, device).report()["среднее"]
            log.writerow([epoch, f"{total / len(train_dl):.4f}", f"{m['mae']:.4f}", f"{m['rmse']:.4f}", f"{time.time() - start:.1f}"])
            f.flush()
            print(f"эпоха {epoch}: train MAE {total / len(train_dl):.3f}, val MAE {m['mae']:.3f}, val RMSE {m['rmse']:.3f}")
            if m["mae"] < best:
                best, best_epoch = m["mae"], epoch
                torch.save({"model": model.state_dict(), "config": cfg, "label": label, "seed": a.seed,
                            "epoch": epoch, "val_mae": best}, out / "best.pt")
            elif epoch - best_epoch >= t["patience"]:
                print("Ранняя остановка")
                break
    print(f"Лучшая эпоха {best_epoch}, val MAE {best:.3f}. Веса: {out / 'best.pt'}")


if __name__ == "__main__":
    main()
