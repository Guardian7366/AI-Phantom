# ai_phantom/eval/stats.py
from __future__ import annotations

import math
from typing import Tuple


def wilson_interval(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """
    Intervalo de confianza de Wilson para una proporción (95% por defecto).
    Es más fiable que el intervalo normal cuando p está cerca de 1.0.
    """
    if n <= 0:
        return 0.0, 1.0
    p = float(successes) / float(n)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)
