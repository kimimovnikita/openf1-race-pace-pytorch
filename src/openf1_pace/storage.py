"""Сохранение и загрузка весов и параметров преобразования признаков."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .config import MODES, Mode
from .features import Encoder
from .model import PaceMLP


def load_network(path: Path) -> PaceMLP:
    weights = torch.load(path, map_location="cpu", weights_only=True)
    #старые файлы использовали nn.Sequential с числовыми ключами
    if "layers.0.weight" in weights:
        weights = {
            k.replace("layers.0.", "hidden.").replace("layers.2.", "output."): v
            for k, v in weights.items()
        }
    hidden, n_inputs = weights["hidden.weight"].shape
    n_outputs = weights["output.weight"].shape[0]
    net = PaceMLP(n_inputs, n_outputs, hidden)
    net.load_state_dict(weights)
    return net.eval()


@dataclass
class TrafficModels:
    """Секторные сети с обоими интервалами. Преобразование признаков общее для всех seed."""

    networks: dict[int, PaceMLP]
    encoder: Encoder

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        for seed, network in self.networks.items():
            torch.save(network.state_dict(), directory / f"sector_{seed}.pt")
        metadata = {"seeds": list(self.networks), "encoder": self.encoder}
        (directory / "encoder.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "TrafficModels":
        metadata = json.loads((directory / "encoder.json").read_text(encoding="utf-8"))
        networks = {
            seed: load_network(directory / f"sector_{seed}.pt") for seed in metadata["seeds"]
        }
        return cls(networks, metadata["encoder"])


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
            networks[mode] = load_network(directory / f"{mode}.pt")
            encoders[mode].setdefault("features", [])
            encoders[mode].setdefault("medians", [0.0] * len(encoders[mode]["center"]))
        linear = np.load(directory / "linear_coefficients.npy", allow_pickle=False)
        return cls(networks, encoders, linear)
