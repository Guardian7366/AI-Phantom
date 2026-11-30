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

Laberintos procedurales (punto 4), mismos roles y tamaños, semillas propias:
  - val_maze_v1 / test_maze_v1 / holdout_maze_v1
Los sets *_v1 de ruido no cambian (mismo generador "noise" y mismas semillas).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np

from ai_phantom.envs.maze import MazeConfig, MazeEnv

SETS_DIR = "results/eval_sets"
WALL_PROB = 0.18

# nombre -> (n_casos, walls_seed_base, reset_seed_base)
SET_SPECS: Dict[str, Tuple[int, int, int]] = {
    "val_v1": (600, 5_000_000, 6_000_000),
    "test_v1": (2000, 7_000_000, 8_000_000),
    "holdout_v1": (2000, 9_000_000, 10_000_000),
    "val_maze_v1": (600, 11_000_000, 12_000_000),
    "test_maze_v1": (2000, 13_000_000, 14_000_000),
    "holdout_maze_v1": (2000, 15_000_000, 16_000_000),
    # Generalización: laberintos 24x24 (solo redes independientes del tamaño)
    "holdout_24": (500, 17_000_000, 18_000_000),
}

# nombre -> (lado de la grilla, min_manhattan). Por defecto 12x12, min_manhattan 6.
SET_GRID: Dict[str, Tuple[int, int]] = {
    "holdout_24": (24, 12),
}

# Generador por set (los que no aparecen usan ruido con WALL_PROB).
# Mezcla de backtracker/prim/wilson con ciclos moderados: la etapa final del currículo.
MAZE_SET_GEN: Dict[str, Any] = {"maze_generator": "mix", "maze_braid": 0.25, "maze_rooms": 0}
SET_GENERATORS: Dict[str, Dict[str, Any]] = {
    "val_maze_v1": MAZE_SET_GEN,
    "test_maze_v1": MAZE_SET_GEN,
    "holdout_maze_v1": MAZE_SET_GEN,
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


def _generation_cfg(name: str | None = None) -> MazeConfig:
    # Misma geometría que el entrenamiento de fase 1 (solo importan paredes/inicio/meta).
    gen = SET_GENERATORS.get(str(name), {})
    size, mh = SET_GRID.get(str(name), (12, 6))
    return MazeConfig(
        height=size, width=size, use_walls=True, wall_prob=WALL_PROB,
        max_steps=256, min_manhattan=mh, **gen,
    )


def build_fixed_set(name: str, path: str | None = None) -> FixedSet:
    n, walls_seed_base, reset_seed_base = SET_SPECS[name]
    env = MazeEnv(_generation_cfg(name), seed=0)
    h, w = env.cfg.height, env.cfg.width
    mh = int(env.cfg.min_manhattan)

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
        "min_manhattan": mh, "height": h, "width": w,
        **({"generator": SET_GENERATORS[name]} if name in SET_GENERATORS else {}),
    })
    np.savez_compressed(path, walls=walls, agents=agents, goals=goals, meta=np.array(meta))
    return fs


def load_or_build_set(name: str) -> FixedSet:
    path = os.path.join(SETS_DIR, f"{name}.npz")
    if not os.path.exists(path):
        return build_fixed_set(name, path)
    d = np.load(path, allow_pickle=False)
    wall_prob = WALL_PROB
    if "meta" in d.files:
        try:
            wall_prob = float(json.loads(str(d["meta"])).get("wall_prob", WALL_PROB))
        except (ValueError, TypeError):
            pass
    return FixedSet(
        name=name,
        walls=d["walls"].astype(bool),
        agents=d["agents"].astype(np.int32),
        goals=d["goals"].astype(np.int32),
        wall_prob=wall_prob,
    )
