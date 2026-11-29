# ai_phantom/eval/fixed_sets.py
"""
Conjuntos de evaluación CONGELADOS.

Cada caso guarda el laberinto completo (paredes), el inicio y la meta, así el
resultado no depende de la versión de numpy ni del RNG del entorno.

Roles (nunca mezclar):
  - val_v1     (600 casos): gate de etapas, promoción, elección de BEST.
  - test_v1    (2000 casos): solo veredicto de parada (candidato a 0.99).
  - holdout_v1 (2000 casos): solo reporte final (scripts/eval_fixed.py);
                             el entrenamiento nunca lo carga.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from ai_phantom.envs.maze import MazeConfig, MazeEnv

SETS_DIR = "results/eval_sets"
WALL_PROB = 0.18

# nombre -> (n_casos, walls_seed_base, reset_seed_base)
SET_SPECS: Dict[str, Tuple[int, int, int]] = {
    "val_v1": (600, 5_000_000, 6_000_000),
    "test_v1": (2000, 7_000_000, 8_000_000),
    "holdout_v1": (2000, 9_000_000, 10_000_000),
}


@dataclass
class FixedSet:
    name: str
    walls: np.ndarray    # (N, H, W) bool
    agents: np.ndarray   # (N, 2) int
    goals: np.ndarray    # (N, 2) int
    wall_prob: float

    def __len__(self) -> int:
        return int(self.walls.shape[0])


def _generation_cfg() -> MazeConfig:
    # Misma geometría que el entrenamiento de fase 1 (solo importan paredes/inicio/meta).
    return MazeConfig(
        height=12, width=12, use_walls=True, wall_prob=WALL_PROB,
        max_steps=256, min_manhattan=6,
    )


def build_fixed_set(name: str, path: str | None = None) -> FixedSet:
    n, walls_seed_base, reset_seed_base = SET_SPECS[name]
    env = MazeEnv(_generation_cfg(), seed=0)
    h, w = env.cfg.height, env.cfg.width

    walls = np.zeros((n, h, w), dtype=bool)
    agents = np.zeros((n, 2), dtype=np.int32)
    goals = np.zeros((n, 2), dtype=np.int32)

    for i in range(n):
        env.rebuild_walls(seed=walls_seed_base + i, wall_prob=WALL_PROB)
        env.reset(seed=reset_seed_base + i, phase=1)
        walls[i] = env.walls
        agents[i] = env.agent
        goals[i] = env.goal

    fs = FixedSet(name=name, walls=walls, agents=agents, goals=goals, wall_prob=WALL_PROB)

    path = path or os.path.join(SETS_DIR, f"{name}.npz")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    meta = json.dumps({
        "name": name, "n": n, "walls_seed_base": walls_seed_base,
        "reset_seed_base": reset_seed_base, "wall_prob": WALL_PROB,
        "min_manhattan": 6, "height": h, "width": w,
    })
    np.savez_compressed(path, walls=walls, agents=agents, goals=goals, meta=np.array(meta))
    return fs


def load_or_build_set(name: str) -> FixedSet:
    path = os.path.join(SETS_DIR, f"{name}.npz")
    if not os.path.exists(path):
        return build_fixed_set(name, path)
    d = np.load(path, allow_pickle=False)
    return FixedSet(
        name=name,
        walls=d["walls"].astype(bool),
        agents=d["agents"].astype(np.int32),
        goals=d["goals"].astype(np.int32),
        wall_prob=WALL_PROB,
    )
