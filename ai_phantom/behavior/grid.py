"""Utilidades de grilla sin dependencias (no importa torch ni el resto del paquete)."""
from __future__ import annotations

from collections import deque
from typing import List, Tuple

import numpy as np

Pos = Tuple[int, int]
_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def neighbors(walls: np.ndarray, p: Pos) -> List[Pos]:
    h, w = walls.shape
    out = []
    for dr, dc in _DIRS:
        r, c = p[0] + dr, p[1] + dc
        if 0 <= r < h and 0 <= c < w and not walls[r, c]:
            out.append((r, c))
    return out


def bfs_dist(walls: np.ndarray, src: Pos) -> np.ndarray:
    """Distancias BFS desde src (-1 = inalcanzable o pared)."""
    h, w = walls.shape
    d = np.full((h, w), -1, dtype=np.int32)
    if walls[src]:
        return d
    d[src] = 0
    q = deque([src])
    while q:
        p = q.popleft()
        for n in neighbors(walls, p):
            if d[n] < 0:
                d[n] = d[p] + 1
                q.append(n)
    return d


def free_cells(walls: np.ndarray) -> List[Pos]:
    return [(int(r), int(c)) for r, c in np.argwhere(~walls)]
