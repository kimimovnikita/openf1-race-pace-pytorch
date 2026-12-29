"""Прогноз изменения времени относительно последнего круга или его секторов."""

import numpy as np
import pandas as pd
import torch
from torch import nn

from .config import TRAINING, Mode
from .features import Encoder, encode, history_matrices


class PaceMLP(nn.Module):
    def __init__(self, n_inputs: int, n_outputs: int, hidden: int = TRAINING.hidden) -> None:
        super().__init__()
        self.hidden = nn.Linear(n_inputs, hidden).double()
        self.output = nn.Linear(hidden, n_outputs).double()

    def initialize(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        width = self.hidden.in_features
        size = self.hidden.out_features
        bound = 1 / np.sqrt(width)
        weights = rng.uniform(-bound, bound, (width, size))
        bias = rng.uniform(-bound, bound, size)
        with torch.no_grad():
            self.hidden.weight.copy_(torch.from_numpy(weights.T))
            self.hidden.bias.copy_(torch.from_numpy(bias))
            #с нулевой поправкой сеть в начале обучения просто повторяет последнее время
            nn.init.zeros_(self.output.weight)
            nn.init.zeros_(self.output.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(torch.relu(self.hidden(x)))


@torch.inference_mode()
def predict(net: PaceMLP, frame: pd.DataFrame, mode: Mode, enc: Encoder) -> np.ndarray:
    net.eval()
    delta = net(torch.from_numpy(encode(frame, mode, enc))).numpy()
    return history_matrices(frame, mode)[0] + delta
