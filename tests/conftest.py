import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def root(tmp_path_factory):
    """Синтетический METR-LA: 6 датчиков на одной дороге, 4 дня, есть пропуски (нули)."""
    base, rng = tmp_path_factory.mktemp("traffic"), np.random.default_rng(0)
    ids = [str(100 + i) for i in range(6)]
    g = base / "sensor_graph"
    g.mkdir()
    (g / "graph_sensor_ids.txt").write_text(",".join(ids))
    pd.DataFrame({"index": range(6), "sensor_id": ids, "latitude": 34 + np.arange(6) / 100,
                  "longitude": -118 - np.arange(6) / 90}).to_csv(g / "graph_sensor_locations.csv", index=False)
    pd.DataFrame([(a, b, 1000.0 * (j - i)) for i, a in enumerate(ids) for j, b in enumerate(ids) if j >= i],
                 columns=["from", "to", "cost"]).to_csv(g / "distances_la_2012.csv", index=False)
    t = pd.date_range("2012-03-01", periods=4 * 288, freq="5min")
    v = 55 + 10 * np.sin(2 * np.pi * np.arange(len(t)) / 288)[:, None] + rng.normal(0, 1, (len(t), 6))
    v[rng.random(v.shape) < 0.05] = 0
    pd.DataFrame(v, index=t, columns=ids)[ids[::-1]].to_csv(base / "METR-LA.csv")  # порядок столбцов нарочно обратный
    return base
