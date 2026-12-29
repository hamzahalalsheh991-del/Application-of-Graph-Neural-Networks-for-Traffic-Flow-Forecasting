"""Анализ набора: размер, пропуски, скорость, временные выборки и граф."""
import argparse
import json
from pathlib import Path

import _path  # noqa: F401
import numpy as np

from trafficgnn.data import FILES, HISTORY, HORIZON, prepare
from trafficgnn.graph import adjacency, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="data")
    ap.add_argument("--name", choices=FILES, default="metr-la")
    ap.add_argument("--threshold", type=float, default=0.1)
    a = ap.parse_args()
    data = prepare(a.root, a.name)
    miss = np.isnan(data.speed)
    r = {"steps": len(data.index), "sensors": data.speed.shape[1], "from": str(data.index[0]), "to": str(data.index[-1]),
         "missing_pct": 100 * float(miss.mean()), "worst_sensor_missing_pct": 100 * float(miss.mean(0).max()),
         "train_mean": data.mean, "train_std": data.std, "graph": summary(adjacency(a.root, a.name, a.threshold)), "splits": {}}
    for split, (s, e) in data.bounds.items():
        r["splits"][split] = {"windows": e - s, "from": str(data.index[s]), "to": str(data.index[e - 1 + HISTORY + HORIZON - 1])}
    print(json.dumps(r, indent=2, ensure_ascii=False))
    out = Path("results") / "analysis" / f"{a.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
