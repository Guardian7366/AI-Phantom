from __future__ import annotations

import torch


def sanitize_logits_keep_neginf(logits: torch.Tensor, nan_repl: float = 0.0) -> torch.Tensor:
    """
    - Mantiene -inf (masking)
    - Reemplaza NaN/+inf con nan_repl
    - NO rescata filas all -inf aquí (eso se maneja en fix_all_neginf_rows)
    """
    if not torch.is_floating_point(logits):
        logits = logits.float()

    # Sin ramas dependientes de datos (no sincroniza CPU<->GPU): -inf se preserva.
    bad = torch.isnan(logits) | torch.isposinf(logits)
    return torch.where(bad, torch.full_like(logits, float(nan_repl)), logits)
