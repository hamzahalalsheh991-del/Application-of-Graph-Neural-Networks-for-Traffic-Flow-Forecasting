"""Модели. Вход (B, HISTORY, N, 2), выход (B, HORIZON, N) в нормализованных единицах."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .data import HORIZON


class GRUBaseline(nn.Module):
    """Временная модель без графа: одна GRU с общими весами для всех датчиков."""

    def __init__(self, hidden: int = 64, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.gru = nn.GRU(2, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, HORIZON)

    def forward(self, x):
        b, t, n, c = x.shape
        _, h = self.gru(x.permute(0, 2, 1, 3).reshape(b * n, t, c))
        return self.head(h[-1]).reshape(b, n, HORIZON).transpose(1, 2)


class GraphConv(nn.Module):
    """Диффузионная свёртка: признаки узла и его соседей на расстоянии до ``order`` шагов."""

    def __init__(self, c_in: int, c_out: int, n_supports: int, order: int, dropout: float):
        super().__init__()
        self.order, self.dropout = order, dropout
        self.mlp = nn.Conv2d(c_in * (1 + order * n_supports), c_out, 1)

    def forward(self, x, supports):  # x: (B, C, N, T)
        out = [x]
        for p in supports:
            h = x
            for _ in range(self.order):
                h = torch.einsum("vw,bcwt->bcvt", p, h)
                out.append(h)
        return F.dropout(self.mlp(torch.cat(out, 1)), self.dropout, self.training)


class GraphWaveNet(nn.Module):
    """Graph WaveNet (Wu et al., 2019): расширенные временные свёртки + графовая свёртка.

    graph = full  – дорожный граф в двух направлениях и обучаемая матрица связей
            fixed – только дорожный граф
            none  – без обмена между датчиками (проверка роли графа)
    """

    def __init__(self, transitions: torch.Tensor, graph: str = "full", channels: int = 32, skip: int = 256,
                 blocks: int = 4, order: int = 2, embed: int = 10, dropout: float = 0.3):
        super().__init__()
        if graph not in ("full", "fixed", "none"):
            raise ValueError(f"Неизвестный режим графа {graph!r}")
        self.graph = graph
        n = transitions.shape[-1]
        self.register_buffer("transitions", transitions)  # (2, N, N): прямой и обратный ход
        if graph == "full":
            self.e1, self.e2 = nn.Parameter(torch.randn(n, embed)), nn.Parameter(torch.randn(embed, n))
        n_sup = {"full": 3, "fixed": 2, "none": 0}[graph]
        self.start = nn.Conv2d(2, channels, 1)
        self.gated, self.mix, self.skips, self.norms = (nn.ModuleList() for _ in range(4))
        self.field = 1
        dilations = [1, 2] * blocks
        for d in dilations:
            self.gated.append(nn.Conv2d(channels, 2 * channels, (1, 2), dilation=(1, d)))
            self.skips.append(nn.Conv2d(channels, skip, 1))
            self.field += d
        for _ in dilations[:-1]:  # выход последнего слоя идёт только в skip-соединение
            self.mix.append(GraphConv(channels, channels, n_sup, order, dropout) if n_sup else nn.Conv2d(channels, channels, 1))
            self.norms.append(nn.BatchNorm2d(channels))
        self.head = nn.Sequential(nn.ReLU(), nn.Conv2d(skip, 2 * skip, 1), nn.ReLU(), nn.Conv2d(2 * skip, HORIZON, 1))

    def supports(self):
        if self.graph == "none":
            return []
        s = list(self.transitions)
        if self.graph == "full":
            s.append(torch.softmax(torch.relu(self.e1 @ self.e2), 1))
        return s

    def forward(self, x):
        x = x.permute(0, 3, 2, 1)  # (B, C, N, T)
        x = self.start(F.pad(x, (max(self.field - x.shape[-1], 0), 0)))
        supports, skip = self.supports(), 0
        for i, gated in enumerate(self.gated):
            a, b = gated(x).chunk(2, 1)
            h = torch.tanh(a) * torch.sigmoid(b)
            skip = skip + self.skips[i](h[..., -1:])
            if i == len(self.mix):
                break
            mix = self.mix[i]
            h = mix(h, supports) if isinstance(mix, GraphConv) else mix(h)
            x = self.norms[i](h + x[..., -h.shape[-1]:])
        return self.head(skip).squeeze(-1)


def build_model(cfg: dict, transitions: torch.Tensor) -> nn.Module:
    cfg = dict(cfg)
    name = cfg.pop("name")
    if name == "gru":
        return GRUBaseline(**cfg)
    if name == "gwnet":
        return GraphWaveNet(transitions, **cfg)
    raise ValueError(f"Неизвестная модель {name!r}")
