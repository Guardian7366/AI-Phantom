# ai_phantom/envs/maze/generators.py
"""
Generadores procedurales de laberintos REALES (pasillos, callejones, ciclos).

Este módulo es opcional: el entorno solo lo usa si MazeConfig.maze_generator
es distinto de "noise". Con el valor por defecto ("noise") el entorno sigue
generando el ruido aleatorio de siempre, bit a bit, y los sets congelados
val_v1 / test_v1 / holdout_v1 no cambian.

Representación: misma que el entorno, una grilla bool (H, W) con True = pared.
Las "salas" del retículo están en coordenadas (2i + oy, 2j + ox); las celdas
entre dos salas son "pasos". Si una dimensión es par (p. ej. 12), sobra una
franja de una celda; el desfase (oy, ox) se elige al azar para que esa franja
no caiga siempre del mismo lado, y algunas de sus celdas se abren
(spare_open) para que la red no aprenda "la fila 11 siempre es pared".

Generadores:
  - backtracker: DFS aleatorio. Pasillos largos y serpenteantes, pocos cruces.
  - prim:        Prim aleatorio. Muchos callejones cortos, más ramificado.
  - wilson:      Árbol uniforme (paseos aleatorios con borrado de bucles).
  - mix:         elige uno de los tres anteriores al azar en cada mapa.

Post-proceso (todo solo ABRE celdas, así que el mapa sigue conexo):
  - braid(p):  cada callejón se abre hacia una sala vecina con probabilidad p,
               creando ciclos (rutas alternativas para perseguir/flanquear).
  - rooms(n):  abre n salitas de 3x3 alineadas al retículo.

Si record=True se devuelve también el orden en que se tallaron las celdas,
para que la interfaz pueda animar la construcción del laberinto.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

Pos = Tuple[int, int]

MAZE_GENERATORS: Tuple[str, ...] = ("backtracker", "prim", "wilson", "mix")
_BASE_GENERATORS: Tuple[str, ...] = ("backtracker", "prim", "wilson")
_DIRS: Tuple[Pos, ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))


@dataclass
class MazeGenResult:
    walls: np.ndarray                      # (H, W) bool, True = pared
    kind: str                              # generador usado (resuelto si era "mix")
    carve_order: List[Pos] = field(default_factory=list)  # vacío si record=False


class _Carver:
    """Grilla de paredes + registro opcional del orden de tallado."""

    def __init__(self, h: int, w: int, record: bool):
        self.walls = np.ones((h, w), dtype=bool)
        self.record = bool(record)
        self.order: List[Pos] = []

    def open(self, r: int, c: int) -> None:
        if self.walls[r, c]:
            self.walls[r, c] = False
            if self.record:
                self.order.append((int(r), int(c)))


class _Lattice:
    """Retículo de salas dentro de la grilla (H, W)."""

    def __init__(self, h: int, w: int, oy: int, ox: int):
        self.h, self.w = h, w
        self.oy, self.ox = oy, ox
        self.rh = (h - oy + 1) // 2
        self.rw = (w - ox + 1) // 2

    def cell(self, i: int, j: int) -> Pos:
        return 2 * i + self.oy, 2 * j + self.ox

    def inside(self, i: int, j: int) -> bool:
        return 0 <= i < self.rh and 0 <= j < self.rw

    def neighbors(self, i: int, j: int) -> List[Pos]:
        return [(i + di, j + dj) for di, dj in _DIRS if self.inside(i + di, j + dj)]

    def link(self, carver: _Carver, a: Pos, b: Pos) -> None:
        """Abre el paso entre dos salas adyacentes y la sala destino."""
        ra, ca = self.cell(*a)
        rb, cb = self.cell(*b)
        carver.open((ra + rb) // 2, (ca + cb) // 2)
        carver.open(rb, cb)


def _pick(rng: np.random.Generator, seq):
    return seq[int(rng.integers(0, len(seq)))]


# -------------------- Generadores base --------------------
def _backtracker(rng: np.random.Generator, lat: _Lattice, carver: _Carver) -> None:
    start = (int(rng.integers(0, lat.rh)), int(rng.integers(0, lat.rw)))
    carver.open(*lat.cell(*start))
    seen = {start}
    stack = [start]
    while stack:
        cur = stack[-1]
        nb = [n for n in lat.neighbors(*cur) if n not in seen]
        if not nb:
            stack.pop()
            continue
        nxt = _pick(rng, nb)
        lat.link(carver, cur, nxt)
        seen.add(nxt)
        stack.append(nxt)


def _prim(rng: np.random.Generator, lat: _Lattice, carver: _Carver) -> None:
    start = (int(rng.integers(0, lat.rh)), int(rng.integers(0, lat.rw)))
    carver.open(*lat.cell(*start))
    inside = {start}
    frontier: List[Tuple[Pos, Pos]] = [(start, n) for n in lat.neighbors(*start)]
    while frontier:
        k = int(rng.integers(0, len(frontier)))
        frontier[k], frontier[-1] = frontier[-1], frontier[k]
        src, dst = frontier.pop()
        if dst in inside:
            continue
        lat.link(carver, src, dst)
        inside.add(dst)
        frontier.extend((dst, n) for n in lat.neighbors(*dst) if n not in inside)


def _wilson(rng: np.random.Generator, lat: _Lattice, carver: _Carver) -> None:
    cells = [(i, j) for i in range(lat.rh) for j in range(lat.rw)]
    order = [cells[int(k)] for k in rng.permutation(len(cells))]
    first = order[0]
    carver.open(*lat.cell(*first))
    in_tree = {first}
    for start in order[1:]:
        if start in in_tree:
            continue
        # paseo aleatorio con borrado de bucles: guardamos la última salida de cada celda
        nxt: Dict[Pos, Pos] = {}
        cur = start
        while cur not in in_tree:
            step = _pick(rng, lat.neighbors(*cur))
            nxt[cur] = step
            cur = step
        cur = start
        while cur not in in_tree:
            step = nxt[cur]
            carver.open(*lat.cell(*cur))
            lat.link(carver, cur, step)
            in_tree.add(cur)
            cur = step


_BUILDERS = {"backtracker": _backtracker, "prim": _prim, "wilson": _wilson}


# -------------------- Post-proceso --------------------
def _open_degree(walls: np.ndarray, r: int, c: int) -> int:
    h, w = walls.shape
    n = 0
    for dr, dc in _DIRS:
        nr, nc = r + dr, c + dc
        if 0 <= nr < h and 0 <= nc < w and not walls[nr, nc]:
            n += 1
    return n


def _braid(rng: np.random.Generator, lat: _Lattice, carver: _Carver, p: float) -> None:
    """Abre callejones (salas con un solo vecino abierto) con probabilidad p."""
    if p <= 0.0:
        return
    walls = carver.walls
    cells = [(i, j) for i in range(lat.rh) for j in range(lat.rw)]
    for k in rng.permutation(len(cells)):
        i, j = cells[int(k)]
        r, c = lat.cell(i, j)
        if _open_degree(walls, r, c) != 1:
            continue  # ya no es callejón (otro braid lo abrió)
        if float(rng.random()) >= p:
            continue
        cands = []
        for ni, nj in lat.neighbors(i, j):
            nr, nc = lat.cell(ni, nj)
            if walls[(r + nr) // 2, (c + nc) // 2]:
                cands.append((ni, nj))
        if not cands:
            continue
        # preferimos unir dos callejones entre sí (elimina dos de una vez)
        dead = [n for n in cands if _open_degree(walls, *lat.cell(*n)) == 1]
        lat.link(carver, (i, j), _pick(rng, dead or cands))


def _rooms(rng: np.random.Generator, lat: _Lattice, carver: _Carver, n: int) -> None:
    """Abre n salitas de 3x3 (2x2 salas del retículo con sus pasos y centro)."""
    if n <= 0 or lat.rh < 2 or lat.rw < 2:
        return
    for _ in range(int(n)):
        i = int(rng.integers(0, lat.rh - 1))
        j = int(rng.integers(0, lat.rw - 1))
        r0, c0 = lat.cell(i, j)
        for r in range(r0, r0 + 3):
            for c in range(c0, c0 + 3):
                carver.open(r, c)


def _open_spare(rng: np.random.Generator, lat: _Lattice, carver: _Carver, p: float) -> None:
    """
    Abre celdas de la franja sobrante (dimensión par) pegadas a una sala abierta,
    para que el borde extra no sea siempre una pared maciza.
    """
    if p <= 0.0:
        return
    h, w = lat.h, lat.w
    walls = carver.walls
    # filas/columnas fuera del rango cubierto por el retículo [o, o + 2*(n-1)]
    last_r = lat.oy + 2 * (lat.rh - 1)
    last_c = lat.ox + 2 * (lat.rw - 1)
    spare_rows = [r for r in (0, h - 1) if r < lat.oy or r > last_r]
    spare_cols = [c for c in (0, w - 1) if c < lat.ox or c > last_c]
    spare: List[Tuple[Pos, Pos]] = []
    for r in spare_rows:
        inner = r + 1 if r == 0 else r - 1
        spare.extend(((r, c), (inner, c)) for c in range(w))
    for c in spare_cols:
        inner = c + 1 if c == 0 else c - 1
        spare.extend(((r, c), (r, inner)) for r in range(h))
    for k in rng.permutation(len(spare)) if spare else []:
        (r, c), (ir, ic) = spare[int(k)]
        if not (0 <= ir < h and 0 <= ic < w):
            continue
        # solo frente a una celda abierta y sin otra celda sobrante abierta al lado
        # (grado exactamente 1), así no se crean bloques 2x2 en el borde
        if walls[ir, ic] or _open_degree(walls, r, c) != 1:
            continue
        if float(rng.random()) < p:
            carver.open(r, c)


# -------------------- API pública --------------------
def generate_maze(
    kind: str,
    rng: np.random.Generator,
    height: int,
    width: int,
    *,
    braid: float = 0.0,
    rooms: int = 0,
    spare_open: float = 0.2,
    record: bool = False,
) -> MazeGenResult:
    """
    Genera un laberinto conexo. Todas las celdas libres quedan en una sola
    componente (los post-procesos solo abren celdas pegadas a celdas abiertas).
    Es reproducible: solo consume aleatoriedad de `rng`.
    """
    kind = str(kind).lower()
    if kind not in MAZE_GENERATORS:
        raise ValueError(f"generador desconocido: {kind!r} (opciones: {MAZE_GENERATORS})")
    h, w = int(height), int(width)
    if h < 3 or w < 3:
        raise ValueError("el laberinto necesita al menos 3x3 celdas")

    if kind == "mix":
        kind = _pick(rng, _BASE_GENERATORS)

    oy = int(rng.integers(0, 2)) if h % 2 == 0 else 0
    ox = int(rng.integers(0, 2)) if w % 2 == 0 else 0
    lat = _Lattice(h, w, oy, ox)
    carver = _Carver(h, w, record)

    _BUILDERS[kind](rng, lat, carver)
    _braid(rng, lat, carver, float(braid))
    _rooms(rng, lat, carver, int(rooms))
    _open_spare(rng, lat, carver, float(spare_open))

    return MazeGenResult(walls=carver.walls, kind=kind, carve_order=carver.order)


def maze_stats(walls: np.ndarray) -> Dict[str, float]:
    """
    Métricas de complejidad de un mapa (para currículo, reportes y tests).
      free_frac:     fracción de celdas libres
      dead_ends:     celdas libres con 1 vecino libre
      corridor_frac: fracción de celdas libres con 2 vecinos libres
      junction_frac: fracción de celdas libres con 3+ vecinos libres
      open_2x2:      bloques 2x2 totalmente libres ("plaza abierta")
    """
    walls = np.asarray(walls, dtype=bool)
    free = ~walls
    p = np.pad(free, 1).astype(np.int32)
    deg = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
    n_free = max(1, int(free.sum()))
    return {
        "free_frac": float(free.sum()) / float(walls.size),
        "dead_ends": float(((deg == 1) & free).sum()),
        "corridor_frac": float(((deg == 2) & free).sum()) / n_free,
        "junction_frac": float(((deg >= 3) & free).sum()) / n_free,
        "open_2x2": float((free[:-1, :-1] & free[1:, :-1] & free[:-1, 1:] & free[1:, 1:]).sum()),
    }


def detour_ratio(dist_map: np.ndarray, start: Pos, goal: Pos) -> Optional[float]:
    """Largo BFS / distancia Manhattan (1.0 = basta ir en línea recta)."""
    d = int(dist_map[int(start[0]), int(start[1])])
    m = abs(int(start[0]) - int(goal[0])) + abs(int(start[1]) - int(goal[1]))
    if d < 0 or m == 0:
        return None
    return float(d) / float(m)
