# ai_phantom/agents/ppo/recurrent_model.py
"""
Red convolucional recurrente (pesos compartidos) para el fantasma.

- Totalmente convolucional: sin Flatten, funciona en cualquier tamaño de grilla.
- Un único bloque convolucional se aplica K veces ("pensar más" = más vueltas).
  Cada vuelta propaga información una celda, como un BFS aprendido.
- En cada vuelta se reinyecta la observación original ("recall") y la
  actualización es con compuerta (tipo GRU), lo que la hace estable aunque en
  inferencia se usen más vueltas que en entrenamiento.
- La acción se lee en la celda del fantasma (logits por celda) y el valor
  combina la celda del fantasma con un resumen global.

Interfaz idéntica a CnnActorCritic: forward(obs) -> (logits[B,A], value[B]).
"""
from __future__ import annotations

import math
import random
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RecurrentConvActorCritic(nn.Module):
    arch_name = "recurrent_conv_v1"

    def __init__(
        self,
        obs_shape: Tuple[int, int, int],
        num_actions: int = 4,
        width: int = 32,
        train_iters: Tuple[int, int] = (20, 32),
        test_iters: int = 40,
    ):
        super().__init__()
        c, _h, _w = obs_shape
        self.obs_shape = tuple(obs_shape)
        self.num_actions = int(num_actions)
        self.width = int(width)
        self.train_iters = (int(train_iters[0]), int(train_iters[1]))
        self.test_iters = int(test_iters)

        cin = c + 1  # + canal de unos: con padding cero, la red "ve" el borde
        self.inp = nn.Conv2d(cin, width, kernel_size=3, padding=1)
        # Un solo conv produce compuerta z y candidato h~ (2*width canales)
        self.block = nn.Conv2d(width + cin, 2 * width, kernel_size=3, padding=1)

        self.pi = nn.Conv2d(width, num_actions, kernel_size=1)
        self.v1 = nn.Linear(3 * width, 64)
        self.v2 = nn.Linear(64, 1)

        self._init_weights()

    def config(self) -> dict:
        return {
            "width": self.width,
            "train_iters": list(self.train_iters),
            "test_iters": self.test_iters,
            "num_actions": self.num_actions,
        }

    def _init_weights(self) -> None:
        for m in (self.inp, self.block):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.pi.weight, gain=0.01)
        nn.init.zeros_(self.pi.bias)
        nn.init.orthogonal_(self.v1.weight, gain=nn.init.calculate_gain("relu"))
        nn.init.zeros_(self.v1.bias)
        nn.init.orthogonal_(self.v2.weight, gain=1.0)
        nn.init.zeros_(self.v2.bias)

    def _pick_iters(self, iters: Optional[int], side: int) -> int:
        if iters is not None:
            return int(iters)
        if self.training:
            return random.randint(self.train_iters[0], self.train_iters[1])
        # En inferencia: más vueltas si la grilla es más grande que la de entrenamiento
        base = max(int(self.obs_shape[1]), int(self.obs_shape[2]))
        return max(self.test_iters, int(math.ceil(self.test_iters * side / float(base))))

    def features(self, obs: torch.Tensor, iters: Optional[int] = None) -> torch.Tensor:
        obs = torch.nan_to_num(obs.to(dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
        ones = torch.ones_like(obs[:, :1])
        x = torch.cat([obs, ones], dim=1)

        h = torch.relu(self.inp(x))
        w = self.width
        for _ in range(self._pick_iters(iters, max(int(obs.shape[2]), int(obs.shape[3])))):
            zc = self.block(torch.cat([h, x], dim=1))
            z = torch.sigmoid(zc[:, :w])
            cand = torch.tanh(zc[:, w:])
            h = (1.0 - z) * h + z * cand
        return h

    def forward(self, obs: torch.Tensor, iters: Optional[int] = None) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.features(obs, iters)                     # [B,W,H,W]
        B = h.size(0)

        agent = obs[:, 1].reshape(B, -1)                  # one-hot del fantasma
        idx = agent.argmax(dim=1)                         # [B]

        pi_map = self.pi(h).reshape(B, self.num_actions, -1)               # [B,A,HW]
        logits = pi_map.gather(2, idx.view(B, 1, 1).expand(B, self.num_actions, 1)).squeeze(-1)

        hf = h.reshape(B, self.width, -1)
        h_agent = hf.gather(2, idx.view(B, 1, 1).expand(B, self.width, 1)).squeeze(-1)
        pooled = torch.cat([h_agent, hf.mean(dim=2), hf.amax(dim=2)], dim=1)
        value = self.v2(F.relu(self.v1(pooled))).squeeze(-1)
        return logits, value
