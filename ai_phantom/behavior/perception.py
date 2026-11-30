"""Percepción del fantasma: línea de visión en la grilla y radio de visión."""
from __future__ import annotations

import numpy as np

from .grid import Pos


def line_of_sight(walls: np.ndarray, a: Pos, b: Pos) -> bool:
    """True si ningún muro bloquea el segmento a->b (los extremos no cuentan).

    Muestrea el segmento con paso de media celda, así una diagonal no se
    cuela entre dos paredes que se tocan por la esquina.
    """
    (r0, c0), (r1, c1) = a, b
    n = 2 * max(abs(r1 - r0), abs(c1 - c0))
    if n <= 1:
        return True
    for i in range(1, n):
        t = i / n
        r = int(round(r0 + (r1 - r0) * t))
        c = int(round(c0 + (c1 - c0) * t))
        if (r, c) != a and (r, c) != b and walls[r, c]:
            return False
    return True


def can_see(walls: np.ndarray, a: Pos, b: Pos, radius: float) -> bool:
    if (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 > radius * radius:
        return False
    return line_of_sight(walls, a, b)


def visible_mask(walls: np.ndarray, pos: Pos, radius: float) -> np.ndarray:
    """Máscara bool (H, W) de celdas libres que `pos` ve dentro del radio."""
    h, w = walls.shape
    m = np.zeros((h, w), dtype=bool)
    r0, c0 = pos
    R = int(np.ceil(radius))
    for r in range(max(0, r0 - R), min(h, r0 + R + 1)):
        for c in range(max(0, c0 - R), min(w, c0 + R + 1)):
            if not walls[r, c] and can_see(walls, pos, (r, c), radius):
                m[r, c] = True
    return m
