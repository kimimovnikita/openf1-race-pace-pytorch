"""Выбор эпох по валидации и финальное обучение с нуля на 2023–2024 годах."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .config import BATCH, BETA, INPUTS, MAX_EPOCHS, MODES, PATIENCE, RATE, SEED, SELECTION_METRIC
from .features import encode, fit_encoder, targets
from .model import PaceMLP, init_model


@dataclass
class Models:
    """Две сети, параметры обработки признаков и линейная регрессия."""

    networks: dict
    encoders: dict
    linear: np.ndarray

    def save(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        for mode, net in self.networks.items():
            torch.save(net.state_dict(), directory / f"{mode}.pt")
        (directory / "encoders.json").write_text(
            json.dumps(self.encoders, indent=2), encoding="utf-8"
        )
        np.save(directory / "linear_coefficients.npy", self.linear)

    @classmethod
    def load(cls, directory: Path):
        encoders = json.loads((directory / "encoders.json").read_text(encoding="utf-8"))
        networks = {}
        for mode in MODES:
            weights = torch.load(directory / f"{mode}.pt", map_location="cpu", weights_only=True)
            hidden, n_inputs = weights["layers.0.weight"].shape
            n_outputs = weights["layers.2.weight"].shape[0]
            net = PaceMLP(n_inputs, n_outputs, hidden).double()
            net.load_state_dict(weights)
            networks[mode] = net.eval()
        linear = np.load(directory / "linear_coefficients.npy", allow_pickle=False)
        return cls(networks, encoders, linear)


# SmoothL1 при beta = 0.01:
# e = y_pred - y_true
# L(e) = 50 * e²,      если |e| < 0.01
# L(e) = |e| - 0.005,  если |e| >= 0.01
# Итоговый штраф — среднее L(e) по всем примерам и выходам сети.
def fit_network(part, mode, epochs, validation=None):  # part - обучающие примеры
    enc = fit_encoder(part, mode)
    x = torch.from_numpy(encode(part, mode, enc))  # готовые стандартизированные признаки
    y = torch.from_numpy(targets(part, mode))  # целевые значения
    net = init_model(x.shape[1], y.shape[1], np.random.default_rng(SEED))
    # создание оптимизатора - обновляет веса на основе вычисленных градиентов. Adam - Adaptive
    # Moment Estimation - учитывает прошлые градиенты
    optimizer = torch.optim.Adam(net.parameters(), lr=RATE)
    # функция потерь. ограничивает влияние крупных промахов на градиент
    criterion = nn.SmoothL1Loss(beta=BETA)
    if validation is not None:  # подготовка валидационной выборки
        # используем параметры нормализации, вычисленные только на обучающих данных.
        val_x = torch.from_numpy(encode(validation[INPUTS], mode, enc))
        val_y = torch.from_numpy(targets(validation, mode))

    shuffle = np.random.default_rng(SEED)
    best_score, best_epoch = np.inf, 0
    history_rows = []
    for epoch in range(1, epochs + 1):
        net.train()  # режим обучения
        # случайный порядок обучающих примеров
        order = torch.from_numpy(shuffle.permutation(len(part)))
        loss_sum = 0.0
        for indices in order.split(BATCH):  # разделяем примеры на группы по BATCH элементов
            optimizer.zero_grad(set_to_none=True)  # очистка градиентов
            # получаем прогноз и вычисляем штраф
            loss = criterion(net(x[indices]), y[indices])
            loss.backward()  # дает понять в каком направлении менять веса
            optimizer.step()  # обновление весов
            loss_sum += loss.item() * len(indices)  # накопление штрафа
        stats = {"epoch": epoch, "train_loss": loss_sum / len(part)}
        if validation is not None:
            net.eval()
            with torch.inference_mode():  # без отслеживания градиентов
                val_delta = net(val_x)  # получаем прогнозируемые изменения времен
                # у прямой сети одна поправка к кругу. У секторной их три.
                # сравниваем поправки отдельно по S1, S2 и S3 до суммирования.
                # сравнение с правильными ответами через SmoothL1
                score = criterion(val_delta, val_y).item()
            stats[SELECTION_METRIC] = score
            if score < best_score:
                best_score, best_epoch = score, epoch
        history_rows.append(stats)
        if validation is not None and epoch - best_epoch >= PATIENCE:
            break
    return net, enc, pd.DataFrame(history_rows)  # net - обученная нейросеть


def train_models(train, val, dev, output: Path):
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    histories, chosen_epochs = {}, {}
    for mode in MODES:
        _, _, curve = fit_network(train, mode, MAX_EPOCHS, val)
        histories[mode] = curve
        best = curve.loc[curve[SELECTION_METRIC].idxmin()]  # берем минимальную ошибку на val
        chosen_epochs[mode] = int(best.epoch)
        print(
            f"{mode} · эпоха {chosen_epochs[mode]} · минимум Smooth L1 на валидации {best[SELECTION_METRIC]:.6f}"
        )
        curve.to_csv(output / f"validation_{mode}.csv", index=False)

    # После выбора числа эпох обучаю обе сети заново на всех примерах до тестового сезона.
    # models - модели. encoders - параметры преобразования признаков
    models, encoders = {}, {}
    for mode in MODES:
        net, enc, curve = fit_network(dev, mode, chosen_epochs[mode])
        models[mode], encoders[mode] = net, enc
        curve.to_csv(output / f"final_{mode}.csv", index=False)  # сохраняем историю обучения
        print(
            f"{mode}: {len(dev):,} примеров, {len(curve)} эпох, "
            f"{sum(p.numel() for p in net.parameters()):,} параметров"
        )
    # подготовка признаков для линейной регрессии
    design = encode(dev, "direct", encoders["direct"])
    # обучение линейной регрессии на методе наименьших квадратов
    beta = np.linalg.lstsq(
        np.column_stack([np.ones(len(dev)), design]), targets(dev, "direct").ravel(), rcond=None
    )[0]
    return Models(models, encoders, beta), histories, chosen_epochs
