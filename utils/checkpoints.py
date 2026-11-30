# utils/checkpoints.py
"""
Elección del checkpoint que usa el juego.

Orden: el mejor checkpoint v2 disponible (el principal o un respaldo de RESTART) y, si no hay
ninguno legible, los del pipeline v1. Así, mientras un entrenamiento desde cero (RESTART) no supere
al v2 anterior, Maze Game sigue usando el anterior en vez de caer al v1 (laberintos de ruido).
"""
from __future__ import annotations

import glob
import os
from typing import List, Optional

import torch

from utils import conf

V2_ARCH = "recurrent_conv_v1"


def v2_candidates() -> List[str]:
    """Checkpoint v2 principal (primero) y respaldos de RESTART, del más nuevo al más viejo."""
    backups = sorted(glob.glob(os.path.join(conf.V2_BACKUP_DIR, "*.pt")), key=os.path.getmtime, reverse=True)
    return ([conf.V2_CKPT] if os.path.exists(conf.V2_CKPT) else []) + backups


def v2_score(path: str) -> Optional[float]:
    """
    Validación guardada en un checkpoint v2 (best_val_fixed_sr). None si no se puede leer o no es v2
    (p. ej. un puntero de Git LFS sin descargar); -0.5 si carga pero no trae la marca.
    """
    try:
        extra = (torch.load(path, map_location="cpu", weights_only=False).get("extra") or {})
    except Exception:
        return None
    if str(extra.get("arch", "")) != V2_ARCH:
        return None
    sr = extra.get("best_val_fixed_sr")
    return float(sr) if sr is not None else -0.5


def pick_v2_checkpoint() -> Optional[str]:
    """El v2 con mejor validación; el principal gana los empates."""
    best, best_score = None, None
    for p in v2_candidates():
        sc = v2_score(p)
        if sc is None:
            continue
        if best is None or sc > best_score:   # estricto: a igualdad se queda el primero (el principal)
            best, best_score = p, sc
    return best


def pick_game_checkpoint() -> Optional[str]:
    v2 = pick_v2_checkpoint()
    if v2 is not None:
        return v2
    for p in (conf.FINAL_1, conf.PHASE_1, conf.PHASE_0):
        if os.path.exists(p):
            return p
    return None
