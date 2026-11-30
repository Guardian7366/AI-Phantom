"""Cerebro del fantasma: decide a dónde CREE que está el jugador y qué tan rápido ir.

No navega: entrega un `target` (celda) que el piloto (la política RL, o el
BFS voraz de `greedy_step` en evaluación) usa donde hoy usa el goal real.
Visión estricta con línea de vista; solo "oye" al jugador si corre o está muy cerca.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .grid import Pos, bfs_dist, free_cells, neighbors
from .perception import can_see, visible_mask


class GhostState(str, enum.Enum):
    PATROL = "patrol"            # sin pistas: recorre lo menos visto
    INVESTIGATE = "investigate"  # oyó algo: va a mirar
    ALERT = "alert"              # acaba de verlo: se frena un instante
    CHASE = "chase"              # lo ve: persigue y acelera
    SEARCH = "search"            # lo perdió: revisa última posición y alrededores


@dataclass
class BrainConfig:
    vision_radius: float = 7.0
    react_ticks: tuple = (2, 4)       # retardo al pasar a ALERT -> CHASE
    patrol_speed: float = 0.85
    investigate_speed: float = 0.95
    search_speed: float = 1.0
    chase_speed: float = 1.15
    search_ticks: int = 45            # cuánto busca antes de volver a patrullar
    lookahead: int = 2                # extrapola la huida N celdas
    look_pause: tuple = (0, 2)        # pausa al llegar a un punto de búsqueda
    hear_error: int = 1               # error (celdas) al localizar un ruido
    stale_cap: int = 60


@dataclass
class BrainOutput:
    target: Optional[Pos]
    speed_mult: float
    state: GhostState
    pause: bool        # True = el fantasma no se mueve este tick
    alert: float       # 0..1 para efectos visuales


class GhostBrain:
    def __init__(self, walls: np.ndarray, rng: np.random.Generator, cfg: Optional[BrainConfig] = None):
        self.walls = walls
        self.rng = rng
        self.cfg = cfg or BrainConfig()
        self._free = free_cells(walls)
        self.state = GhostState.PATROL
        self.seen_t = np.full(walls.shape, -10**6, dtype=np.int64)
        self.last_pos: Optional[Pos] = None
        self.last_vel = (0, 0)
        self._prev_seen: Optional[Pos] = None
        self.target: Optional[Pos] = None
        self.focus: Optional[Pos] = None   # centro de la búsqueda
        self.react_left = 0
        self.pause_left = 0
        self.search_until = 0

    # ---- helpers ----
    def _pick_stale(self, ghost: Pos, t: int, focus: Optional[Pos]) -> Pos:
        dg = bfs_dist(self.walls, ghost)
        df = bfs_dist(self.walls, focus) if focus is not None else None
        best, best_s = ghost, -1e18
        for c in self._free:
            if c == ghost or dg[c] < 0:
                continue
            stale = min(t - int(self.seen_t[c]), self.cfg.stale_cap)
            s = stale - 0.5 * dg[c] + self.rng.random() * 0.5
            if df is not None and df[c] >= 0:
                s -= 0.8 * df[c]
            if s > best_s:
                best, best_s = c, s
        return best

    def _extrapolate(self) -> Pos:
        p = self.last_pos
        for _ in range(self.cfg.lookahead):
            q = (p[0] + self.last_vel[0], p[1] + self.last_vel[1])
            if 0 <= q[0] < self.walls.shape[0] and 0 <= q[1] < self.walls.shape[1] and not self.walls[q]:
                p = q
            else:
                break
        return p

    def _noisy(self, p: Pos) -> Pos:
        e = self.cfg.hear_error
        for _ in range(8):
            q = (p[0] + int(self.rng.integers(-e, e + 1)), p[1] + int(self.rng.integers(-e, e + 1)))
            if 0 <= q[0] < self.walls.shape[0] and 0 <= q[1] < self.walls.shape[1] and not self.walls[q]:
                return q
        return p

    # ---- paso principal ----
    def update(self, ghost: Pos, player: Pos, noise_radius: float, t: int) -> BrainOutput:
        cfg = self.cfg
        self.seen_t[visible_mask(self.walls, ghost, cfg.vision_radius)] = t
        sees = can_see(self.walls, ghost, player, cfg.vision_radius)
        heard = (not sees) and noise_radius > 0 and (
            (ghost[0] - player[0]) ** 2 + (ghost[1] - player[1]) ** 2 <= noise_radius ** 2)

        if sees:
            if self._prev_seen is not None:
                self.last_vel = (int(np.sign(player[0] - self._prev_seen[0])),
                                 int(np.sign(player[1] - self._prev_seen[1])))
            self._prev_seen = player
            self.last_pos = player
            if self.state not in (GhostState.CHASE, GhostState.ALERT):
                self.state = GhostState.ALERT
                self.react_left = int(self.rng.integers(cfg.react_ticks[0], cfg.react_ticks[1] + 1))
            if self.state == GhostState.ALERT:
                self.react_left -= 1
                if self.react_left <= 0:
                    self.state = GhostState.CHASE
            if self.state == GhostState.CHASE:
                self.target = player
            return self._out(t, pause=(self.state == GhostState.ALERT))

        self._prev_seen = None
        if self.state in (GhostState.CHASE, GhostState.ALERT) and self.last_pos is not None:
            self.state = GhostState.SEARCH
            self.focus = self._extrapolate()
            self.target = self.focus
            self.search_until = t + cfg.search_ticks
        elif heard and self.state in (GhostState.PATROL, GhostState.INVESTIGATE, GhostState.SEARCH):
            spot = self._noisy(player)
            if self.state != GhostState.SEARCH:
                self.state = GhostState.INVESTIGATE
            self.focus = spot
            self.target = spot
            self.search_until = max(self.search_until, t + cfg.search_ticks // 2)

        if self.pause_left > 0:
            self.pause_left -= 1
            return self._out(t, pause=True)

        arrived = self.target is None or ghost == self.target or self.seen_t[self.target] >= t
        if arrived:
            if self.state == GhostState.INVESTIGATE:
                self.state = GhostState.SEARCH
                self.search_until = t + cfg.search_ticks // 2
            if self.state == GhostState.SEARCH and t >= self.search_until:
                self.state = GhostState.PATROL
                self.focus = None
            use_focus = self.focus if self.state == GhostState.SEARCH else None
            self.target = self._pick_stale(ghost, t, use_focus)
            self.pause_left = int(self.rng.integers(cfg.look_pause[0], cfg.look_pause[1] + 1))
        return self._out(t, pause=False)

    def _out(self, t: int, pause: bool) -> BrainOutput:
        c = self.cfg
        mult = {GhostState.PATROL: c.patrol_speed, GhostState.INVESTIGATE: c.investigate_speed,
                GhostState.SEARCH: c.search_speed, GhostState.CHASE: c.chase_speed,
                GhostState.ALERT: 0.0}[self.state]
        alert = {GhostState.PATROL: 0.0, GhostState.INVESTIGATE: 0.4, GhostState.SEARCH: 0.5,
                 GhostState.ALERT: 0.8, GhostState.CHASE: 1.0}[self.state]
        return BrainOutput(self.target, mult, self.state, pause, alert)


def greedy_step(walls: np.ndarray, ghost: Pos, target: Optional[Pos], rng: np.random.Generator) -> Pos:
    """Piloto de respaldo para evaluar sin red: un paso BFS hacia target."""
    if target is None or target == ghost:
        return ghost
    d = bfs_dist(walls, target)
    opts = neighbors(walls, ghost)
    if not opts:
        return ghost
    return min(opts, key=lambda q: d[q] + rng.random() * 1e-3)
