"""Сводная таблица: среднее ± отклонение по запускам с разными seed."""
import json
from pathlib import Path

import pandas as pd


def main():
    rows = []
    for path in sorted(Path("results").glob("*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        rows += [dict(dataset=r["dataset"], horizon=h, model=r["model"], **m) for h, m in r["test"].items()]
    if not rows:
        raise SystemExit("Нет результатов. Сначала выполните scripts/baselines.py и scripts/evaluate.py")
    df = pd.DataFrame(rows)
    print("| Набор | Горизонт | Модель | Запусков | MAE | RMSE | MAPE, % |\n|---|---|---|---|---|---|---|")
    for (ds, h), part in df.groupby(["dataset", "horizon"]):
        groups = sorted(part.groupby("model"), key=lambda g: g[1].mae.mean())
        for model, g in groups:
            cells = [f"{g[m].mean():.2f}" + (f" ± {g[m].std():.2f}" if len(g) > 1 else "") for m in ("mae", "rmse", "mape")]
            print("|", " | ".join([ds, h, model, str(len(g)), *cells]), "|")


if __name__ == "__main__":
    main()
