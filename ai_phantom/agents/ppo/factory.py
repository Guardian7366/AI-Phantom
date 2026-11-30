# ai_phantom/agents/ppo/factory.py
"""
Construcción de modelos por nombre de arquitectura.

Los checkpoints nuevos guardan extra["arch"] y extra["arch_cfg"]; los viejos
no tienen esas claves y se cargan como "cnn_flatten_v0" (CnnActorCritic).
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch

from .model import CnnActorCritic
from .recurrent_model import RecurrentConvActorCritic

LEGACY_ARCH = "cnn_flatten_v0"


def build_model(arch: str, obs_shape: Tuple[int, int, int], num_actions: int = 4, **cfg: Any) -> torch.nn.Module:
    if arch == LEGACY_ARCH:
        return CnnActorCritic(obs_shape=obs_shape, num_actions=num_actions)
    if arch == RecurrentConvActorCritic.arch_name:
        cfg = dict(cfg)
        cfg.pop("num_actions", None)
        return RecurrentConvActorCritic(obs_shape=obs_shape, num_actions=num_actions, **cfg)
    raise ValueError(f"arquitectura desconocida: {arch}")


def arch_of(model: torch.nn.Module) -> Tuple[str, Dict[str, Any]]:
    if isinstance(model, RecurrentConvActorCritic):
        return RecurrentConvActorCritic.arch_name, model.config()
    return LEGACY_ARCH, {}


def arch_from_extra(extra: Optional[Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
    extra = extra or {}
    return str(extra.get("arch", LEGACY_ARCH)), dict(extra.get("arch_cfg", {}) or {})


def is_size_agnostic(model: torch.nn.Module) -> bool:
    return isinstance(model, RecurrentConvActorCritic)
