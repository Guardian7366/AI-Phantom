# ai_phantom/envs/maze/curriculum.py
"""
Currículo por COMPLEJIDAD del laberinto (punto 4).

En vez de subir solo la densidad del ruido (wall_prob), cada etapa define el
tipo de mapa: primero ruido (lo que el fantasma ya domina), luego laberintos
con muchos ciclos y salitas (fáciles: casi siempre hay otra ruta) y al final
laberintos casi perfectos con callejones (hay que planear y retroceder).

Este módulo no toca el entrenamiento por sí solo: train_phase1.py puede usar
apply_stage(env.cfg, stage) antes de cada rebuild_walls().
"""
from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any, Dict, List, Sequence

import numpy as np

from .generators import maze_stats


@dataclass(frozen=True)
class MazeStage:
    name: str
    generator: str = "noise"     # "noise" | "backtracker" | "prim" | "wilson" | "mix"
    wall_prob: float = 0.18      # solo para "noise"
    braid: float = 0.0
    rooms: int = 0
    min_manhattan: int = 6

    def cfg_overrides(self) -> Dict[str, Any]:
        return {
            "maze_generator": self.generator,
            "wall_prob": float(self.wall_prob),
            "maze_braid": float(self.braid),
            "maze_rooms": int(self.rooms),
            "min_manhattan": int(self.min_manhattan),
        }


# De menor a mayor complejidad (callejones y rodeos crecientes).
DEFAULT_MAZE_CURRICULUM: List[MazeStage] = [
    MazeStage("noise_light", generator="noise", wall_prob=0.10),
    MazeStage("noise_full", generator="noise", wall_prob=0.18),
    MazeStage("maze_open", generator="backtracker", braid=0.8, rooms=2),
    MazeStage("maze_loops", generator="backtracker", braid=0.5, rooms=1),
    MazeStage("maze_mixed", generator="mix", braid=0.4, rooms=1),
    MazeStage("maze_hard", generator="mix", braid=0.25, rooms=0, min_manhattan=8),
]


def apply_stage(cfg: Any, stage: MazeStage) -> None:
    """Escribe los campos de la etapa en un MazeConfig (en el lugar)."""
    for k, v in stage.cfg_overrides().items():
        setattr(cfg, k, v)


def stage_at(index: int, stages: Sequence[MazeStage] = DEFAULT_MAZE_CURRICULUM) -> MazeStage:
    """Etapa por índice, recortado a [0, len-1]."""
    i = int(max(0, min(int(index), len(stages) - 1)))
    return stages[i]


def complexity_score(walls: np.ndarray) -> float:
    """
    Puntaje simple de complejidad de un mapa (más alto = más difícil):
    más pasillos y callejones, menos plazas abiertas.
    """
    s = maze_stats(walls)
    return float(s["corridor_frac"] + 0.05 * s["dead_ends"] - 0.01 * s["open_2x2"])


class StageSampler:
    """
    Elige la etapa del currículo para cada episodio nuevo.

    La etapa "actual" avanza con el progreso de la sesión (0..1) desde
    `start`; el 30 % de los episodios repasa una etapa anterior al azar para
    no olvidar lo ya aprendido (p. ej. el ruido, donde el fantasma ya es casi perfecto).

    El JUEGO usa este mismo muestreo con progreso 1.0 (`sample_game_stage`): los mapas
    que se juegan son los de la etapa final del entrenamiento más el mismo repaso,
    así que entrenar y jugar comparten dificultad por construcción.
    """

    def __init__(self, stages: Sequence[MazeStage] = DEFAULT_MAZE_CURRICULUM, start: int = 0, review: float = 0.3):
        self.stages = list(stages)
        self.start = int(max(0, min(start, len(self.stages) - 1)))
        self.review = float(review)

    def current_index(self, progress: float) -> int:
        span = len(self.stages) - self.start
        return self.start + min(span - 1, int(max(0.0, min(1.0, progress)) * span))

    def pick(self, progress: float) -> int:
        cur = self.current_index(progress)
        if cur > 0 and random.random() < self.review:
            return random.randint(0, cur - 1)
        return cur


GAME_PROGRESS = 1.0   # el juego usa la distribución de la etapa final del currículo


def sample_game_stage() -> MazeStage:
    """Etapa de laberinto para una partida del juego (misma mezcla que el final del entrenamiento)."""
    sp = StageSampler(DEFAULT_MAZE_CURRICULUM, start=0)
    return sp.stages[sp.pick(GAME_PROGRESS)]
