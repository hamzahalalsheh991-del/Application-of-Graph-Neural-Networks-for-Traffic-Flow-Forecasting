import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from trafficgnn.data import HISTORY, HORIZON, Windows, prepare, split_bounds
from trafficgnn.graph import adjacency, summary, transition
from trafficgnn.metrics import Accumulator, masked_mae
from trafficgnn.models import GraphWaveNet, GRUBaseline

REPO = Path(__file__).resolve().parents[1]


def test_split_sizes():
    b = split_bounds(34272)
    assert [e - s for s, e in b.values()] == [23974, 3425, 6850]


def test_graph(root):
    w = adjacency(root, "metr-la")
    assert np.allclose(np.diag(w), 1) and w[1, 0] == 0 and w[0, 1] > w[0, 2]
    assert ((w == 0) | (w >= 0.1)).all()
    assert np.allclose(transition(w).sum(1), 1)
    assert summary(w)["nodes"] == 6


def test_missing_and_no_future_leak(root):
    d = prepare(root, "metr-la")
    assert np.isnan(d.speed).any() and np.isfinite(d.inputs).all() and np.nanmin(d.speed) > 0
    t, n = np.argwhere(np.isnan(d.speed[1:]) & np.isfinite(d.speed[:-1]))[0]
    assert d.inputs[t + 1, n, 0] == d.inputs[t, n, 0]
    assert d.mean == pytest.approx(np.nanmean(d.speed[: d.train_steps]), rel=1e-5)


def test_windows(root):
    d = prepare(root, "metr-la")
    x, y = Windows(d, "test")[0]
    s = d.bounds["test"][0]
    assert x.shape == (HISTORY, 6, 2) and y.shape == (HORIZON, 6)
    np.testing.assert_array_equal(y.numpy(), d.speed[s + HISTORY : s + HISTORY + HORIZON])


def test_metrics():
    y = torch.tensor([[[10.0, float("nan")]]])
    p = torch.tensor([[[12.0, 99.0]]])
    assert masked_mae(p, y).item() == pytest.approx(2)
    acc = Accumulator(1, 2)
    acc.add(p, y)
    assert acc.report()["среднее"] == pytest.approx({"mae": 2, "rmse": 2, "mape": 20})
    assert acc.by_sensor()[1]["mae"] is None


@pytest.mark.parametrize("graph", ["full", "fixed", "none"])
def test_graph_controls_information_flow(root, graph):
    w = adjacency(root, "metr-la")
    m = GraphWaveNet(torch.from_numpy(np.stack([transition(w), transition(w.T)])), graph, channels=8, skip=16).eval()
    x = torch.randn(2, HISTORY, 6, 2)
    out = m(x)
    assert out.shape == (2, HORIZON, 6)
    x2 = x.clone()
    x2[:, :, 5] += 1  # меняется только датчик 5
    changed = (m(x2) - out).abs().amax((0, 1)) > 1e-6
    assert changed[5] and bool(changed[4]) == (graph != "none")


def test_all_parameters_used(root):
    w = adjacency(root, "metr-la")
    tr = torch.from_numpy(np.stack([transition(w), transition(w.T)]))
    for m in (GRUBaseline(8), GraphWaveNet(tr, channels=8, skip=16)):
        m(torch.randn(2, HISTORY, 6, 2)).sum().backward()
        assert all(p.grad is not None for p in m.parameters())


@pytest.mark.parametrize("model", [dict(name="gru", hidden=8, layers=1), dict(name="gwnet", graph="full", channels=8, skip=16)])
def test_full_pipeline(root, tmp_path, model):
    cfg = dict(model=model, data=dict(root=str(root), name="metr-la", threshold=0.1, fill="ffill"),
               train=dict(epochs=2, batch_size=32, lr=0.01, weight_decay=0.0, patience=5))
    (tmp_path / "m.yaml").write_text(yaml.safe_dump(cfg))

    def run(script, *args):
        subprocess.run([sys.executable, REPO / "scripts" / script, *map(str, args)], check=True, cwd=tmp_path)

    ckpt = tmp_path / "runs" / "x" / "best.pt"
    run("analyze_dataset.py", "--root", root)
    run("baselines.py", "--root", root)
    run("train.py", "--config", tmp_path / "m.yaml", "--out", ckpt.parent)
    run("evaluate.py", "--checkpoint", ckpt)
    run("compare.py")
    run("visualize.py", "--root", root)
    run("visualize.py", "--checkpoint", ckpt)
    assert "60 мин" in json.loads((tmp_path / "results" / "x.json").read_text(encoding="utf-8"))["test"]
    assert len(list((tmp_path / "results" / "figures").glob("*.png"))) == 3
