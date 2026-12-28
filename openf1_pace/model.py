"""Нейросеть с одним скрытым слоем и прогноз поправки к последнему кругу."""

import numpy as np
import torch
from torch import nn

from .config import HIDDEN
from .features import encode, history_matrices


# создание класса нейросети (MultiLayer Perceptron), наследование от nn.Module
class PaceMLP(nn.Module):
    def __init__(self, n_inputs, n_outputs, hidden=HIDDEN):
        super().__init__()  # поля из родительского класса
        # ReLu - Rectified Linear Unit max(0,x)
        self.layers = nn.Sequential(
            nn.Linear(n_inputs, hidden), nn.ReLU(), nn.Linear(hidden, n_outputs)
        )

    def forward(self, x):
        return self.layers(x)


# создание конкретного экземпляра нейросети, rng - генератор чисел numpy
def init_model(n_inputs, n_outputs, rng):
    net = PaceMLP(n_inputs, n_outputs).double()
    bound = 1 / np.sqrt(n_inputs)  # границы начальных весов
    # генерация случайных весов равномерным распределением
    weights = rng.uniform(-bound, bound, (n_inputs, HIDDEN))
    bias = rng.uniform(-bound, bound, HIDDEN)  # генерация смещений
    with torch.no_grad():
        # сами задаем случайные веса в модель
        net.layers[0].weight.copy_(torch.from_numpy(weights.T))
        net.layers[0].bias.copy_(torch.from_numpy(bias))  # сами задаем случайный байас
        nn.init.zeros_(net.layers[2].weight)  # обнуление 2 слоя
        nn.init.zeros_(net.layers[2].bias)  # обнуление 2 слоя
    return net


@torch.inference_mode()  # декоратор, что получаем только прогноз
# enc - словарь параметров преобразования признаков из fit_encoder. Функция возвращает готовый
# прогноз для обученной нейросети
def predict(net, frame, mode, enc):
    net.eval()  # режим оценки
    # получение прогноза изменения времени
    delta = net(torch.from_numpy(encode(frame, mode, enc))).numpy()
    return history_matrices(frame, mode)[0] + delta
