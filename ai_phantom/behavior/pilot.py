"""Piloto RL: convierte un objetivo CREÍDO (celda) en la acción de la política.

Es el puente entre el cerebro (percepción parcial) y la red entrenada: el entorno
recibe el objetivo creído donde antes recibía la posición real del jugador.
Requiere torch; el resto del paquete `behavior` no.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from .grid import Pos


class RLPilot:
    def __init__(self, policy, env):
        self.policy = policy
        self.env = env
        try:
            self.device = next(policy.model.parameters()).device
        except Exception:
            self.device = torch.device("cpu")

    def set_target(self, target: Pos) -> None:
        """Inyecta el objetivo creído como `goal` (y su canal de distancia si el modelo lo usa)."""
        env = self.env
        env.goal = (int(target[0]), int(target[1]))
        if bool(getattr(env.cfg, "include_dist_channel", False)):
            from ai_phantom.envs.maze.maze_utils import bfs_distance_map  # solo checkpoints v1
            env._dist_map = bfs_distance_map(env.walls, env.goal)

    def act(self, target: Pos, deterministic: bool = True) -> int:
        self.set_target(target)
        obs = torch.from_numpy(self.env._make_obs()).unsqueeze(0).float().to(self.device)
        with torch.no_grad():
            out = self.policy.act(obs, deterministic=deterministic)
        return int(out.action.item())


def load_policy(ckpt_path: str, device: Optional[torch.device] = None) -> Tuple[Any, Any, Dict[str, Any]]:
    """Carga (policy, MazeConfig, extra) de un checkpoint v1 o v2 (solo para evaluación)."""
    from ai_phantom.agents.ppo import Policy
    from ai_phantom.agents.ppo.factory import arch_from_extra, build_model
    from ai_phantom.core import load_checkpoint
    from ai_phantom.envs.maze.maze_env import MazeConfig, MazeEnv

    device = device or torch.device("cpu")
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    extra_pre = payload.get("extra", {}) or {}
    cfg = {"height": 12, "width": 12, "use_walls": True, "wall_prob": 0.18, "max_steps": 256,
           "min_manhattan": 6, "include_dist_channel": True, "include_goal": True,
           "include_visited": True, "include_step_channel": True,
           "terminate_on_loop": False, "loop_terminate_hits": 999999}
    ck_cfg = extra_pre.get("env_cfg") or {}
    fields = MazeConfig.__dataclass_fields__.keys()
    cfg.update({k: v for k, v in ck_cfg.items() if k in fields})
    cfg["terminate_on_loop"], cfg["loop_terminate_hits"], cfg["include_goal"] = False, 999999, True
    mcfg = MazeConfig(**cfg)
    obs0, _ = MazeEnv(mcfg, seed=0).reset(seed=0, phase=1)
    arch, arch_cfg = arch_from_extra(extra_pre)
    model = build_model(arch, tuple(obs0.shape), **arch_cfg)
    extra = load_checkpoint(path=ckpt_path, model=model, optimizer=None, map_location=device, restore_rng=False)
    model.to(device).eval()
    policy = Policy(model=model, enable_action_mask=True, nan_repl=0.0, fallback_action=0)
    return policy, mcfg, extra
