# utils/maze_visuals.py
"""
Capa visual del laberinto (solo dibujo; no toca la lógica ni la IA).

Qué hace:
- Carga los sprites de assets/sprites/hd (32x32, pixel art) y cachea cada
  frame ya escalado al tamaño de celda, para no reescalar en cada frame.
- Pre-renderiza el fondo (suelo con variantes + paredes con autotiling de
  4 bits) una sola vez por laberinto y tamaño de celda.
- Interpola al fantasma y al jugador entre celdas para que se deslicen en
  vez de teletransportarse.
- Anima los estados visuales del fantasma (idle, move, chase, alert,
  catch) y del jugador (idle, scared, caught), más efectos (aparición,
  rastro, "!", explosión al atrapar, X de clic inválido).

Cómo conectarlo a otros módulos (percepción del fantasma, jugador móvil):
- `visuals.ghost_mode` y `visuals.player_mode` aceptan None (automático,
  calculado solo con la distancia Manhattan visible en pantalla) o un modo
  explícito. Para el fantasma: "idle", "patrol", "search", "move", "chase",
  "alert". Para el jugador: "idle", "scared".
- `visuals.set_player_pos(pos)` mueve (e interpola) al jugador.
- `visuals.on_ghost_step(prev, new, action, step_ms)` mueve al fantasma.

Nada de este archivo llama a BFS ni al modelo.
"""
from __future__ import annotations

import json
import math
import os
import random
from typing import Dict, List, Optional, Tuple

import pygame

Pos = Tuple[int, int]

HD_ROOT = os.path.join("assets", "sprites", "hd")

# Acciones del entorno: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT
ACTION_DIR = {0: "up", 1: "down", 2: "left", 3: "right"}

# Máscara de autotiling: vecino pared arriba=1, derecha=2, abajo=4, izquierda=8
_NEIGH = ((-1, 0, 1), (0, 1, 2), (1, 0, 4), (0, -1, 8))

# Distancia (Manhattan) a la que el fantasma "persigue" visualmente
CHASE_DIST = 4

GHOST_MODES = ("idle", "patrol", "search", "move", "chase", "alert")
PLAYER_MODES = ("idle", "scared")


def _now() -> int:
    return pygame.time.get_ticks()


def _ease(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


class _Anim:
    """Animación por frames: nombre base + número de frames + ms por frame."""

    def __init__(self, name: str, count: int, ms: int, loop: bool):
        self.name = name
        self.count = count
        self.ms = max(1, ms)
        self.loop = loop

    def frame_at(self, elapsed_ms: int) -> int:
        i = int(elapsed_ms // self.ms)
        if self.loop:
            return i % self.count
        return min(i, self.count - 1)

    def duration(self) -> int:
        return self.count * self.ms

    def path(self, i: int) -> str:
        return f"{self.name}_{i}.png"


class _OneShot:
    """Efecto de una sola vez anclado a una posición en celdas (float)."""

    def __init__(self, anim: _Anim, pos: Tuple[float, float], scale: float = 1.0, dy: float = 0.0):
        self.anim = anim
        self.pos = pos
        self.scale = scale
        self.dy = dy
        self.start = _now()

    def alive(self) -> bool:
        return _now() - self.start < self.anim.duration()


class _Mover:
    """Posición interpolada en celdas: va de `a` a `b` durante `dur` ms."""

    def __init__(self):
        self.a: Optional[Pos] = None
        self.b: Optional[Pos] = None
        self.t0 = 0
        self.dur = 1

    def place(self, pos: Optional[Pos]) -> None:
        self.a = self.b = pos
        self.t0 = _now()

    def move(self, a: Pos, b: Pos, dur: int) -> None:
        # Si llega un paso nuevo antes de terminar el anterior, parte de donde
        # está dibujado ahora para que no haya saltos.
        cur = self.current()
        self.a = (cur[0], cur[1]) if cur is not None else a
        self.b = b
        self.t0 = _now()
        self.dur = max(1, int(dur))

    def current(self) -> Optional[Tuple[float, float]]:
        if self.b is None:
            return None
        if self.a is None:
            return (float(self.b[0]), float(self.b[1]))
        t = _ease((_now() - self.t0) / self.dur)
        return (self.a[0] + (self.b[0] - self.a[0]) * t, self.a[1] + (self.b[1] - self.a[1]) * t)

    def moving(self) -> bool:
        return self.a is not None and self.a != self.b and _now() - self.t0 < self.dur


class MazeVisuals:
    def __init__(self, root: str = HD_ROOT):
        self.root = root
        self._raw: Dict[str, pygame.Surface] = {}
        self._scaled: Dict[Tuple[str, int, int], pygame.Surface] = {}
        self.anims: Dict[str, _Anim] = {}
        self._load_manifest()

        # Fondo cacheado
        self._bg: Optional[pygame.Surface] = None
        self._bg_key = None
        self._walls = None
        self._seed = 0
        self._torches: List[Pos] = []

        # Personajes
        self.ghost = _Mover()
        self.player = _Mover()
        self.ghost_dir = "down"
        self.ghost_mode: Optional[str] = None   # None = automático
        self.player_mode: Optional[str] = None  # None = automático
        self._was_chasing = False
        self._mode_t0 = _now()

        # Estados terminales
        self._catch_t0: Optional[int] = None
        self._catch_pos: Optional[Pos] = None

        # Efectos
        self.fx: List[_OneShot] = []
        self._build_t0 = _now()

    # ------------------------------------------------------------------
    # Carga
    # ------------------------------------------------------------------
    def _load_manifest(self) -> None:
        defaults = {
            "phantom/phantom_idle": (6, 140, True),
            "phantom/phantom_alert": (4, 105, False),
            "phantom/phantom_catch": (6, 85, False),
            "player/player_idle": (4, 180, True),
            "player/player_scared": (4, 110, True),
            "player/player_caught": (6, 100, False),
            "fx/fx_spawn": (6, 80, False),
            "fx/fx_trail": (4, 75, False),
            "fx/fx_alert_mark": (3, 95, False),
            "fx/fx_catch_burst": (6, 75, False),
            "fx/fx_invalid": (4, 90, False),
        }
        for d in ACTION_DIR.values():
            defaults[f"phantom/phantom_move_{d}"] = (4, 110, True)
            defaults[f"phantom/phantom_chase_{d}"] = (4, 75, True)

        try:
            with open(os.path.join(self.root, "manifest.json"), "r", encoding="utf-8") as fh:
                man = json.load(fh)
            for f in man.get("files", []):
                if "animation" in f:
                    defaults[f["animation"]] = (
                        int(f["frame_count"]),
                        int(f["frame_duration_ms"]),
                        bool(f.get("loop", False)),
                    )
        except Exception:
            pass

        for name, (n, ms, loop) in defaults.items():
            self.anims[name] = _Anim(name, n, ms, loop)

    def _img(self, rel: str) -> pygame.Surface:
        s = self._raw.get(rel)
        if s is None:
            s = pygame.image.load(os.path.join(self.root, rel)).convert_alpha()
            self._raw[rel] = s
        return s

    def sprite(self, rel: str, w: int, h: Optional[int] = None) -> pygame.Surface:
        """Sprite escalado (nearest neighbor) y cacheado por tamaño."""
        h = w if h is None else h
        key = (rel, int(w), int(h))
        s = self._scaled.get(key)
        if s is None:
            s = pygame.transform.scale(self._img(rel), (max(1, int(w)), max(1, int(h))))
            self._scaled[key] = s
        return s

    # ------------------------------------------------------------------
    # Eventos del juego
    # ------------------------------------------------------------------
    def reset(self, walls, ghost_pos: Pos, seed: int = 0) -> None:
        """Nuevo laberinto: invalida el fondo y reinicia animaciones."""
        self._walls = walls.copy()
        self._seed = int(seed)
        self._bg = None
        self._bg_key = None
        self.ghost.place(tuple(ghost_pos))
        self.player.place(None)
        self.ghost_dir = "down"
        self._was_chasing = False
        self._catch_t0 = None
        self._catch_pos = None
        self.fx.clear()
        self._build_t0 = _now()
        self._mode_t0 = _now()
        self._pick_torches()

    def set_player_pos(self, pos: Optional[Pos], dur_ms: int = 0) -> None:
        if pos is None:
            self.player.place(None)
            return
        if self.player.b is None or dur_ms <= 0:
            self.player.place(tuple(pos))
        else:
            self.player.move(self.player.b, tuple(pos), dur_ms)

    def on_player_placed(self, pos: Pos) -> None:
        self.set_player_pos(pos)
        self.fx.append(_OneShot(self.anims["fx/fx_spawn"], (float(pos[0]), float(pos[1])), scale=1.4))

    def on_invalid_click(self, pos: Pos) -> None:
        self.fx.append(_OneShot(self.anims["fx/fx_invalid"], (float(pos[0]), float(pos[1]))))

    def on_ghost_step(self, prev: Pos, new: Pos, action, step_ms: int) -> None:
        if isinstance(action, int) and action in ACTION_DIR:
            self.ghost_dir = ACTION_DIR[action]
        prev, new = tuple(prev), tuple(new)
        if prev != new:
            self.fx.append(_OneShot(self.anims["fx/fx_trail"], (float(prev[0]), float(prev[1])), scale=0.8, dy=0.15))
        self.ghost.move(prev, new, step_ms)

    def on_catch(self, pos: Pos) -> None:
        self._catch_t0 = _now()
        self._catch_pos = tuple(pos)
        p = (float(pos[0]), float(pos[1]))
        self.fx.append(_OneShot(self.anims["fx/fx_catch_burst"], p, scale=1.6))

    # ------------------------------------------------------------------
    # Fondo (suelo + paredes autotile), cacheado
    # ------------------------------------------------------------------
    def _is_wall(self, r: int, c: int) -> bool:
        h, w = self._walls.shape
        if r < 0 or c < 0 or r >= h or c >= w:
            return True  # el borde exterior cuenta como pared para unir bien
        return bool(self._walls[r, c])

    def _mask(self, r: int, c: int) -> int:
        m = 0
        for dr, dc, bit in _NEIGH:
            if self._is_wall(r + dr, c + dc):
                m |= bit
        return m

    def _pick_torches(self) -> None:
        self._torches = []
        if self._walls is None:
            return
        rng = random.Random(self._seed ^ 0x7A11)
        h, w = self._walls.shape
        cands = [(r, c) for r in range(h) for c in range(w) if self._walls[r, c] and self._mask(r, c) == 15]
        rng.shuffle(cands)
        self._torches = cands[: max(0, min(2, len(cands) // 6))]

    def _floor_tile(self, r: int, c: int) -> str:
        rng = random.Random((self._seed * 73856093) ^ (r * 19349663) ^ (c * 83492791))
        x = rng.random()
        if x < 0.05:
            return f"tiles/floor/floor_detail_{rng.randrange(2)}.png"
        return f"tiles/floor/floor_{rng.randrange(4)}.png"

    def _wall_tile(self, r: int, c: int) -> str:
        m = self._mask(r, c)
        if m == 15:
            if (r, c) in self._torches:
                return "tiles/wall/wall_torch.png"
            rng = random.Random((self._seed * 2654435761) ^ (r * 40503) ^ (c * 9973))
            if rng.random() < 0.15:
                return f"tiles/wall/wall_variant_{rng.randrange(2)}.png"
        return f"tiles/wall/wall_{m:02d}.png"

    def _build_bg(self, rows: int, cols: int, cell: int, border: int) -> pygame.Surface:
        W = cols * cell + 2 * border
        H = rows * cell + 2 * border
        bg = pygame.Surface((W, H)).convert()
        # Marco exterior con el tile de borde
        bt = self.sprite("tiles/wall/wall_border.png", cell)
        for y in range(0, H, cell):
            for x in range(0, W, cell):
                bg.blit(bt, (x, y))
        for r in range(rows):
            for c in range(cols):
                x, y = border + c * cell, border + r * cell
                bg.blit(self.sprite(self._floor_tile(r, c), cell), (x, y))
        return bg

    def _get_bg(self, rows: int, cols: int, cell: int, border: int) -> pygame.Surface:
        key = (rows, cols, cell, border, id(self._walls))
        if self._bg is None or self._bg_key != key:
            self._bg = self._build_bg(rows, cols, cell, border)
            self._bg_key = key
            self._walls_layer = None
        return self._bg

    def _get_walls_layer(self, rows: int, cols: int, cell: int) -> pygame.Surface:
        layer = getattr(self, "_walls_layer", None)
        if layer is None:
            layer = pygame.Surface((cols * cell, rows * cell), pygame.SRCALPHA).convert_alpha()
            for r in range(rows):
                for c in range(cols):
                    if self._walls[r, c]:
                        layer.blit(self.sprite(self._wall_tile(r, c), cell), (c * cell, r * cell))
            self._walls_layer = layer
        return layer

    # ------------------------------------------------------------------
    # Estados visuales
    # ------------------------------------------------------------------
    def _auto_chasing(self, running: bool) -> bool:
        g, p = self.ghost.b, self.player.b
        if not running or g is None or p is None:
            return False
        return abs(g[0] - p[0]) + abs(g[1] - p[1]) <= CHASE_DIST

    def _ghost_anim(self, running: bool) -> Tuple[_Anim, int]:
        now = _now()
        if self._catch_t0 is not None:
            return self.anims["phantom/phantom_catch"], now - self._catch_t0

        mode = self.ghost_mode
        if mode is None:
            if not running:
                mode = "idle"
            else:
                mode = "chase" if self._auto_chasing(running) else "move"

        chasing = mode in ("chase", "alert")
        if chasing and not self._was_chasing:
            # Entra en persecución: "!" sobre la cabeza
            gp = self.ghost.current()
            if gp is not None:
                self.fx.append(_OneShot(self.anims["fx/fx_alert_mark"], gp, scale=0.8, dy=-0.85))
            self._mode_t0 = now
        self._was_chasing = chasing

        if mode == "alert":
            return self.anims["phantom/phantom_alert"], now - self._mode_t0
        if mode == "idle":
            return self.anims["phantom/phantom_idle"], now
        kind = "chase" if mode == "chase" else "move"
        return self.anims[f"phantom/phantom_{kind}_{self.ghost_dir}"], now

    def _player_anim(self, running: bool) -> Tuple[_Anim, int]:
        now = _now()
        if self._catch_t0 is not None:
            # El jugador reacciona un instante después del zarpazo
            return self.anims["player/player_caught"], max(0, now - self._catch_t0 - 120)
        mode = self.player_mode
        if mode is None:
            mode = "scared" if self._auto_chasing(running) else "idle"
        return self.anims[f"player/player_{mode}"], now

    # ------------------------------------------------------------------
    # Dibujo
    # ------------------------------------------------------------------
    @staticmethod
    def layout(area: pygame.Rect, rows: int, cols: int) -> Tuple[pygame.Rect, int, int]:
        """
        Calcula (grid_rect, cell, border) con celda entera (sin costuras) y
        medio tile de marco alrededor del laberinto.
        """
        cell = int(min(area.width / (cols + 1.0), area.height / (rows + 1.0)))
        cell = max(4, cell)
        border = cell // 2
        grid = pygame.Rect(0, 0, cols * cell, rows * cell)
        grid.center = area.center
        return grid, cell, border

    def _cell_px(self, grid: pygame.Rect, cell: int, rc: Tuple[float, float]) -> Tuple[float, float]:
        r, c = rc
        return grid.left + (c + 0.5) * cell, grid.top + (r + 0.5) * cell

    def _blit_centered(self, screen, surf, cx, cy):
        screen.blit(surf, (int(round(cx - surf.get_width() / 2)), int(round(cy - surf.get_height() / 2))))

    def draw(
        self,
        screen: pygame.Surface,
        grid: pygame.Rect,
        cell: int,
        border: int,
        *,
        state: str,
        hover: Optional[Pos] = None,
        hover_ok: bool = False,
    ) -> None:
        if self._walls is None:
            return
        rows, cols = self._walls.shape
        now = _now()
        running = state == "running"

        # 1) Fondo cacheado (marco + suelo)
        bg = self._get_bg(rows, cols, cell, border)
        screen.blit(bg, (grid.left - border, grid.top - border))

        # 2) Paredes. Al empezar un laberinto, aparecen en una ola diagonal.
        walls = self._get_walls_layer(rows, cols, cell)
        build_ms = 520
        el = now - self._build_t0
        if el >= build_ms:
            screen.blit(walls, grid.topleft)
        else:
            span = rows + cols
            front = (el / build_ms) * (span + 3)
            for r in range(rows):
                for c in range(cols):
                    if not self._walls[r, c]:
                        continue
                    k = front - (r + c)
                    if k <= 0:
                        continue
                    t = _ease(min(1.0, k / 3.0))
                    size = max(1, int(cell * (0.6 + 0.4 * t)))
                    tile = self.sprite(self._wall_tile(r, c), size)
                    if t < 1.0:
                        tile = tile.copy()
                        tile.set_alpha(int(255 * t))
                    self._blit_centered(screen, tile, grid.left + (c + 0.5) * cell, grid.top + (r + 0.5) * cell)

        # 3) Llama de antorchas (brillo cálido parpadeante)
        if el >= build_ms:
            for (r, c) in self._torches:
                flick = 0.75 + 0.25 * math.sin(now / 90.0 + r * 3.1 + c)
                rad = int(cell * 0.9 * flick)
                glow = pygame.Surface((rad * 2, rad * 2), pygame.SRCALPHA)
                pygame.draw.circle(glow, (255, 150, 60, 34), (rad, rad), rad)
                pygame.draw.circle(glow, (255, 190, 90, 40), (rad, rad), rad // 2)
                cx, cy = self._cell_px(grid, cell, (r, c))
                screen.blit(glow, (int(cx - rad), int(cy - rad)), special_flags=pygame.BLEND_RGBA_ADD)

        # 4) Cursor de colocación
        if hover is not None and state == "placing":
            hr, hc = hover
            rect = pygame.Rect(grid.left + hc * cell, grid.top + hr * cell, cell, cell)
            tint = pygame.Surface((cell, cell), pygame.SRCALPHA)
            tint.fill((60, 220, 200, 45) if hover_ok else (230, 60, 70, 55))
            screen.blit(tint, rect.topleft)
            pulse = 1.0 + 0.06 * math.sin(now / 140.0)
            cur = self.sprite("ui/ui_cursor.png", int(cell * pulse))
            self._blit_centered(screen, cur, rect.centerx, rect.centery)
            if not hover_ok:
                x = self.sprite("fx/fx_invalid_0.png", int(cell * 0.7)).copy()
                x.set_alpha(150)
                self._blit_centered(screen, x, rect.centerx, rect.centery)

        # 5) Rastro (debajo de los personajes)
        self.fx = [f for f in self.fx if f.alive()]
        for f in self.fx:
            if f.anim.name == "fx/fx_trail":
                self._draw_fx(screen, grid, cell, f)

        # 6) Personajes, ordenados por fila para que el de abajo tape al de arriba
        actors = []
        pp = self.player.current()
        if pp is not None:
            actors.append(("player", pp))
        gp = self.ghost.current()
        if gp is not None:
            if self._catch_t0 is not None and self._catch_pos is not None:
                gp = (float(self._catch_pos[0]), float(self._catch_pos[1]))
            actors.append(("ghost", gp))
        actors.sort(key=lambda a: (a[1][0], a[0] == "ghost"))

        for who, pos in actors:
            cx, cy = self._cell_px(grid, cell, pos)
            if who == "player":
                self._draw_player(screen, cell, cx, cy, running)
            else:
                self._draw_ghost(screen, cell, cx, cy, running)

        # 7) Efectos por encima
        for f in self.fx:
            if f.anim.name != "fx/fx_trail":
                self._draw_fx(screen, grid, cell, f)

        # 8) Viñeta suave sobre el laberinto
        screen.blit(self._vignette(grid.width + 2 * border, grid.height + 2 * border), (grid.left - border, grid.top - border))

    def _draw_fx(self, screen, grid, cell, f: _OneShot) -> None:
        i = f.anim.frame_at(_now() - f.start)
        size = int(cell * f.scale)
        cx, cy = self._cell_px(grid, cell, f.pos)
        self._blit_centered(screen, self.sprite(f.anim.path(i), size), cx, cy + f.dy * cell)

    def _draw_player(self, screen, cell, cx, cy, running) -> None:
        anim, el = self._player_anim(running)
        sh = self.sprite("player/player_shadow.png", cell)
        self._blit_centered(screen, sh, cx, cy)
        self._blit_centered(screen, self.sprite(anim.path(anim.frame_at(el)), cell), cx, cy)

    def _draw_ghost(self, screen, cell, cx, cy, running) -> None:
        now = _now()
        anim, el = self._ghost_anim(running)
        bob = math.sin(now / 260.0) * cell * 0.04
        chasing = anim.name.startswith("phantom/phantom_chase") or anim.name == "phantom/phantom_alert"

        # Aura (más grande y pulsante al perseguir)
        pulse = 1.0 + (0.10 if chasing else 0.04) * math.sin(now / (110.0 if chasing else 240.0))
        g = self.sprite("phantom/phantom_glow.png", int(cell * 1.5 * pulse))
        self._blit_centered(screen, g, cx, cy + bob)
        if chasing:
            red = self.sprite("phantom/phantom_glow.png", int(cell * 1.2 * pulse)).copy()
            red.fill((255, 70, 70, 255), special_flags=pygame.BLEND_RGBA_MULT)
            red.set_alpha(90)
            self._blit_centered(screen, red, cx, cy + bob)

        sh = self.sprite("phantom/phantom_shadow.png", int(cell * (0.9 - 0.05 * bob / max(1, cell * 0.04))))
        self._blit_centered(screen, sh, cx, cy + cell * 0.06)

        size = int(cell * (1.08 if self._catch_t0 is not None else 1.0))
        self._blit_centered(screen, self.sprite(anim.path(anim.frame_at(el)), size), cx, cy + bob - cell * 0.04)

    def _vignette(self, w: int, h: int) -> pygame.Surface:
        key = ("__vignette__", w, h)
        v = self._scaled.get(key)
        if v is None:
            v = pygame.Surface((w, h), pygame.SRCALPHA)
            steps = 14
            for i in range(steps):
                a = int(70 * (1 - i / steps) ** 2)
                inset = int(i * min(w, h) / (steps * 5))
                pygame.draw.rect(v, (5, 6, 12, a), pygame.Rect(inset, inset, w - 2 * inset, h - 2 * inset), max(1, min(w, h) // (steps * 5)))
            self._scaled[key] = v
        return v
