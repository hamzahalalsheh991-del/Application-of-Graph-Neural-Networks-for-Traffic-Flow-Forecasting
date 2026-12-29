"""MAE, RMSE и MAPE. Пропущенные измерения (NaN в y) не учитываются."""
import numpy as np
import torch

STEPS = {"15 мин": 2, "30 мин": 5, "60 мин": 11}


def masked_mae(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    ok = torch.isfinite(y)
    return ((pred - torch.nan_to_num(y)).abs() * ok).sum() / ok.sum().clamp(min=1)


class Accumulator:
    """Суммы ошибок отдельно для каждого шага прогноза и датчика."""

    def __init__(self, horizon: int, nodes: int):
        self.s = np.zeros((4, horizon, nodes))  # |e|, e^2, |e|/y, количество

    def add(self, pred, y):
        pred, y = np.asarray(pred, np.float64), np.asarray(y, np.float64)
        ok = np.isfinite(y)
        e = np.where(ok, pred - np.nan_to_num(y), 0.0)
        ape = np.abs(e) / np.where(ok, y, 1.0)
        self.s += np.stack([np.abs(e).sum(0), (e**2).sum(0), ape.sum(0), ok.sum(0)])

    @staticmethod
    def _scores(s) -> dict:
        a, q, p, n = (float(v) for v in s)
        if n == 0:
            return {"mae": None, "rmse": None, "mape": None}
        return {"mae": a / n, "rmse": (q / n) ** 0.5, "mape": 100 * p / n}

    def report(self) -> dict:
        r = {name: self._scores(self.s[:, i].sum(1)) for name, i in STEPS.items() if i < self.s.shape[1]}
        r["среднее"] = self._scores(self.s.sum((1, 2)))
        return r

    def by_sensor(self) -> list:
        return [self._scores(self.s[:, :, j].sum(1)) for j in range(self.s.shape[2])]
