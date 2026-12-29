"""Сохранение и загрузка весов и параметров преобразования признаков."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .config import MODES, Mode
from .features import Encoder
from .model import PaceMLP


@dataclass
class Models:
    """Две сети, параметры обработки признаков и линейная регрессия."""

    networks: dict[Mode, PaceMLP]
    encoders: dict[Mode, Encoder]
    linear: np.ndarray

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        for mode, net in self.networks.items():
            torch.save(net.state_dict(), directory / f"{mode}.pt")
        (directory / "encoders.json").write_text(
            json.dumps(self.encoders, indent=2), encoding="utf-8"
        )
        np.save(directory / "linear_coefficients.npy", self.linear)

    @classmethod
    def load(cls, directory: Path) -> "Models":
        encoders = json.loads((directory / "encoders.json").read_text(encoding="utf-8"))
        networks = {}
        for mode in MODES:
            weights = torch.load(directory / f"{mode}.pt", map_location="cpu", weights_only=True)
            # Старые файлы использовали nn.Sequential с числовыми ключами.
            if "layers.0.weight" in weights:
                weights = {
                    k.replace("layers.0.", "hidden.").replace("layers.2.", "output."): v
                    for k, v in weights.items()
                }
                encoders[mode].setdefault("features", [])
                encoders[mode].setdefault("medians", [0.0] * len(encoders[mode]["center"]))
            hidden, n_inputs = weights["hidden.weight"].shape
            n_outputs = weights["output.weight"].shape[0]
            net = PaceMLP(n_inputs, n_outputs, hidden).double()
            net.load_state_dict(weights)
            networks[mode] = net.eval()
        linear = np.load(directory / "linear_coefficients.npy", allow_pickle=False)
        return cls(networks, encoders, linear)
