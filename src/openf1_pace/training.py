"""Обучение сетей и выбор числа эпох на отложенных гонках."""

import logging
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from .config import MODES, SELECTION_METRIC, TRAINING, Mode
from .features import Encoder, encode, fit_encoder, targets
from .model import PaceMLP
from .storage import Models

logger = logging.getLogger(__name__)


def configure_torch() -> None:
    torch.manual_seed(TRAINING.seed)
    torch.set_num_threads(TRAINING.cpu_threads)
    torch.use_deterministic_algorithms(True)


def train_epoch(
    net: PaceMLP,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    shuffle: np.random.Generator,
) -> float:
    net.train()
    order = torch.from_numpy(shuffle.permutation(len(x)))
    total = 0.0
    for indices in order.split(TRAINING.batch_size):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(net(x[indices]), y[indices])
        loss.backward()
        optimizer.step()
        total += loss.item() * len(indices)
    return total / len(x)


def fit_network(
    part: pd.DataFrame,
    mode: Mode,
    epochs: int,
    validation: pd.DataFrame | None = None,
    *,
    seed: int = TRAINING.seed,
    variant: str = "base",
    features: list[str] | None = None,
) -> tuple[PaceMLP, Encoder, pd.DataFrame]:
    """При валидации возвращает веса лучшей эпохи, при финальном обучении — последней."""
    enc = fit_encoder(part, mode, variant, features=features)
    x = torch.from_numpy(encode(part, mode, enc))
    y = torch.from_numpy(targets(part, mode))
    net = PaceMLP(x.shape[1], y.shape[1])
    net.initialize(seed)
    optimizer = torch.optim.Adam(net.parameters(), lr=TRAINING.learning_rate)
    criterion = nn.SmoothL1Loss(beta=TRAINING.beta)
    if validation is not None:
        val_x = torch.from_numpy(encode(validation, mode, enc))
        val_y = torch.from_numpy(targets(validation, mode))

    shuffle = np.random.default_rng(seed)
    best_score, best_epoch, best_weights = np.inf, 0, None
    rows = []
    for epoch in range(1, epochs + 1):
        loss = train_epoch(net, optimizer, criterion, x, y, shuffle)
        row = {"epoch": epoch, "train_loss": loss}
        rows.append(row)
        if validation is None:
            continue
        net.eval()
        with torch.inference_mode():
            #при сложении ошибки +0,2 с на первом секторе и -0,2 с на втором дадут 0
            score = criterion(net(val_x), val_y).item()
        row[SELECTION_METRIC] = score
        if score < best_score:
            best_score, best_epoch = score, epoch
            #сохраняю копию, потому что на следующей эпохе веса изменятся
            best_weights = deepcopy(net.state_dict())
        if epoch - best_epoch >= TRAINING.patience:
            break
    if best_weights is not None:
        net.load_state_dict(best_weights)
    return net, enc, pd.DataFrame(rows)


def best_epoch(history: pd.DataFrame) -> int:
    return int(history.loc[history[SELECTION_METRIC].idxmin(), "epoch"])


@dataclass
class TrainingResult:
    models: Models
    validation: dict[Mode, pd.DataFrame]
    epochs: dict[Mode, int]
    final: dict[Mode, pd.DataFrame]


def train_models(train: pd.DataFrame, val: pd.DataFrame, dev: pd.DataFrame) -> TrainingResult:
    configure_torch()
    histories, epochs, final = {}, {}, {}
    networks, encoders = {}, {}
    for mode in MODES:
        _, _, histories[mode] = fit_network(train, mode, TRAINING.max_epochs, val)
        epochs[mode] = best_epoch(histories[mode])
        logger.debug("%s, эпох: %d", mode, epochs[mode])
        #после выбора числа эпох обучаю заново уже с гонками из val
        networks[mode], encoders[mode], final[mode] = fit_network(dev, mode, epochs[mode])

    design = encode(dev, "direct", encoders["direct"])
    linear = np.linalg.lstsq(
        np.column_stack([np.ones(len(dev)), design]), targets(dev, "direct").ravel(), rcond=None
    )[0]
    return TrainingResult(Models(networks, encoders, linear), histories, epochs, final)
