"""Jugador móvil: energía al correr, evasor programado y aparición lejos/oculta.

Unidad de tiempo: 1 tick = 1 paso base del fantasma (95 ms en el juego).
Las velocidades son celdas por tick.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .grid import Pos, bfs_dist, free_cells, neighbors
from .perception import can_see, line_of_sight


@dataclass
class PlayerConfig:
    walk_speed: float = 0.70       # caminando: más lento que el fantasma
    sprint_speed: float = 1.00     # corriendo: igual al paso base del fantasma
    sprint_drain: float = 0.045    # energía por tick corriendo (~22 ticks de carrera)
    regen_walk: float = 0.010
    regen_idle: float = 0.030
    exhaust_until: float = 0.30    # tras agotarse no puede correr hasta recuperar esto
    noise_walk: float = 2.0        # radio (celdas) al que el fantasma lo oye
    noise_sprint: float = 6.0
    noise_idle: float = 0.0


class Stamina:
    """Energía del jugador. Correr gasta, caminar/quieto recupera."""

    def __init__(self, cfg: Optional[PlayerConfig] = None):
        self.cfg = cfg or PlayerConfig()
        self.energy = 1.0
        self.exhausted = False

    def tick(self, want_sprint: bool, moving: bool) -> Tuple[float, float]:
        """Avanza un tick. Devuelve (velocidad celdas/tick, radio de ruido)."""
        c = self.cfg
        sprint = bool(want_sprint and moving and not self.exhausted and self.energy > 0.0)
        if sprint:
            self.energy = max(0.0, self.energy - c.sprint_drain)
            if self.energy <= 0.0:
                self.exhausted = True
            return c.sprint_speed, c.noise_sprint
        self.energy = min(1.0, self.energy + (c.regen_walk if moving else c.regen_idle))
        if self.exhausted and self.energy >= c.exhaust_until:
            self.exhausted = False
        if not moving:
            return 0.0, c.noise_idle
        return c.walk_speed, c.noise_walk


def spawn_far_hidden(
    walls: np.ndarray,
    ghost: Pos,
    rng: np.random.Generator,
    pct: float = 75.0,
    vision_radius: float = 7.0,
) -> Pos:
    """Celda en el cuartil más lejano (BFS) y fuera de la línea de visión del fantasma.

    Si no hay ninguna, relaja primero la visión y luego la distancia.
    """
    d = bfs_dist(walls, ghost)
    cells = [c for c in free_cells(walls) if c != ghost and d[c] > 0]
    if not cells:
        return ghost
    thr = np.percentile([d[c] for c in cells], pct)
    far = [c for c in cells if d[c] >= thr]
    hidden = [c for c in far if not can_see(walls, ghost, c, vision_radius)]
    pool = hidden or far
    return pool[int(rng.integers(len(pool)))]


class ScriptedEvader:
    """Evasor que imita a una persona frente a la pantalla.

    Un humano ve todo el mapa, así que por defecto conoce la posición del fantasma
    (`full_view=True`); con `full_view=False` solo lo ve en línea de vista.
    - Si el fantasma está a menos de `flee_dist` pasos huye hacia la zona que alcanza antes que él.
    - Corre cuando el fantasma está cerca y le queda energía.
    - Si no sabe dónde está, camina despacio a un escondite lejano / se queda quieto.
    """

    def __init__(self, walls: np.ndarray, rng: np.random.Generator,
                 cfg: Optional[PlayerConfig] = None, vision_radius: float = 7.0,
                 memory_ticks: int = 8, sprint_dist: int = 6,
                 full_view: bool = True, flee_dist: int = 10):
        self.full_view = full_view
        self.flee_dist = flee_dist
        self.walls = walls
        self.rng = rng
        self.stamina = Stamina(cfg)
        self.vr = vision_radius
        self.memory = memory_ticks
        self.sprint_dist = sprint_dist
        self.acc = 0.0
        self._last_ghost: Optional[Pos] = None
        self._last_seen_t = -10**9
        self.noise = 0.0
        self.sprinting = False
        self._wander: Optional[Pos] = None
        self._rest = 0

    def _territory(self, cand: Pos, ghost: Pos, dg: np.ndarray) -> float:
        de = bfs_dist(self.walls, cand)
        mine = (de >= 0) & ((dg < 0) | (de < dg))
        return float(mine.sum()) + 0.5 * float(min(de[ghost], 20) if de[ghost] >= 0 else 20)

    def step(self, pos: Pos, ghost: Pos, t: int) -> Pos:
        """Devuelve la nueva posición del jugador en este tick."""
        if self.full_view:
            close = bfs_dist(self.walls, ghost)[pos]
            if 0 <= close <= self.flee_dist:
                self._last_ghost, self._last_seen_t = ghost, t
        elif can_see(self.walls, ghost, pos, self.vr) or can_see(self.walls, pos, ghost, self.vr):
            self._last_ghost, self._last_seen_t = ghost, t
        threat = self._last_ghost is not None and (t - self._last_seen_t) <= self.memory
        if not threat:
            return self._wander_step(pos)
        moving = True
        dist_g = bfs_dist(self.walls, self._last_ghost)[pos] if threat else 99
        want_sprint = bool(threat and 0 <= dist_g <= self.sprint_dist)
        speed, self.noise = self.stamina.tick(want_sprint, moving)
        self.sprinting = want_sprint and speed >= self.stamina.cfg.sprint_speed
        self.acc += speed
        if self.acc < 1.0:
            return pos
        self.acc -= 1.0
        dg = bfs_dist(self.walls, self._last_ghost)
        opts = neighbors(self.walls, pos) + [pos]
        best = max(opts, key=lambda q: self._territory(q, self._last_ghost, dg) + self.rng.random() * 0.2)
        return best

    def _wander_step(self, pos: Pos) -> Pos:
        """Sin amenaza conocida: se mueve despacio entre rincones y descansa."""
        if self._rest > 0:
            self._rest -= 1
            self.stamina.tick(False, False)
            self.noise = 0.0
            return pos
        if self._wander is None or self._wander == pos:
            if self._wander == pos or self.rng.random() < 0.5:
                self._rest = int(self.rng.integers(6, 13))
                self._wander = None
                return pos
            d = bfs_dist(self.walls, pos)
            near = [c for c in free_cells(self.walls) if 2 <= d[c] <= 8]
            self._wander = near[int(self.rng.integers(len(near)))] if near else None
            if self._wander is None:
                return pos
        speed, self.noise = self.stamina.tick(False, True)
        self.acc += speed
        if self.acc < 1.0:
            return pos
        self.acc -= 1.0
        d = bfs_dist(self.walls, self._wander)
        opts = neighbors(self.walls, pos)
        return min(opts, key=lambda q: d[q]) if opts else pos
