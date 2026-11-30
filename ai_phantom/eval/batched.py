# ai_phantom/eval/batched.py
"""
Evaluación POR LOTES sobre un conjunto fijo de casos.

- Una sola llamada a la red por paso para todos los episodios activos.
- Política determinista (argmax sobre logits enmascarados). Sin BFS.
- Dos modos:
    "game"   : como la pantalla de juego (sin terminar por loops; solo 256 pasos).
    "strict" : como el entrenamiento (termina tras 3 golpes de loop).
- Devuelve SR, intervalo de Wilson y causas de fallo.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Optional

import numpy as np
import torch

from ai_phantom.agents.ppo.action_mask import mask_invalid_actions
from ai_phantom.agents.ppo.logits_utils import sanitize_logits_keep_neginf
from ai_phantom.agents.ppo.logits_utils_extra import fix_all_neginf_rows
from ai_phantom.envs.maze import MazeConfig, MazeEnv

from .fixed_sets import FixedSet
from .stats import wilson_interval


def eval_env_config(base: MazeConfig, mode: str) -> MazeConfig:
    cfg = MazeConfig(**dict(base.__dict__))
    if mode == "game":
        cfg.terminate_on_loop = False
        cfg.loop_terminate_hits = 999_999
    elif mode == "strict":
        cfg.terminate_on_loop = True
        cfg.loop_terminate_hits = 3
    else:
        raise ValueError(f"mode inválido: {mode}")
    return cfg


@torch.no_grad()
def evaluate_cases(
    model: torch.nn.Module,
    fixed: FixedSet,
    base_cfg: MazeConfig,
    *,
    mode: str = "game",
    batch: int = 250,
    enable_mask: bool = True,
    max_cases: Optional[int] = None,
) -> Dict[str, Any]:
    cfg = eval_env_config(base_cfg, mode)
    # La grilla la define el conjunto (p.ej. holdout_24), no el checkpoint
    cfg.height, cfg.width = int(fixed.walls.shape[1]), int(fixed.walls.shape[2])
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device

    n_total = len(fixed) if max_cases is None else min(int(max_cases), len(fixed))
    pool = [MazeEnv(cfg, seed=0) for _ in range(min(batch, n_total))]

    causes: Counter = Counter()
    successes = 0
    steps_success = 0
    stretch_sum = 0.0
    fail_idx: list[int] = []

    for start in range(0, n_total, batch):
        idxs = list(range(start, min(start + batch, n_total)))
        envs = pool[: len(idxs)]
        obs_list = []
        opt_dist = []
        for env, i in zip(envs, idxs):
            obs, _ = env.load_case(fixed.walls[i], fixed.agents[i], fixed.goals[i])
            obs_list.append(obs)
            opt_dist.append(int(env._dist_map[env.agent[0], env.agent[1]]))

        active = list(range(len(envs)))
        obs_arr = np.stack(obs_list, axis=0)  # (B,C,H,W)
        results: Dict[int, Dict[str, Any]] = {}

        while active:
            obs_t = torch.from_numpy(obs_arr[active]).to(device=device, dtype=torch.float32)
            logits, _ = model(obs_t)
            logits = mask_invalid_actions(obs_t, logits, enable=enable_mask, fallback_action=0)
            logits = sanitize_logits_keep_neginf(logits, nan_repl=0.0)
            logits = fix_all_neginf_rows(logits, fill=0.0, fallback_action=0)
            actions = torch.argmax(logits, dim=-1).cpu().numpy()

            still = []
            for k, a in zip(active, actions):
                nobs, _r, done, info = envs[k].step(int(a))
                if done:
                    results[k] = {
                        "reached": bool(info.get("reached", False)),
                        "reason": str(info.get("term_reason", "other")),
                        "steps": int(envs[k].t),
                    }
                else:
                    obs_arr[k] = nobs
                    still.append(k)
            active = still

        for k, i in enumerate(idxs):
            r = results[k]
            if r["reached"]:
                successes += 1
                steps_success += r["steps"]
                stretch_sum += r["steps"] / max(1, opt_dist[k])
                causes["reached"] += 1
            else:
                reason = r["reason"] if r["reason"] in ("timeout", "loop") else "other"
                causes[reason] += 1
                fail_idx.append(int(i))

    if was_training:
        model.train()

    lo, hi = wilson_interval(successes, n_total)
    return {
        "set": fixed.name,
        "mode": mode,
        "n": int(n_total),
        "successes": int(successes),
        "sr": successes / float(max(1, n_total)),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "avg_steps_success": steps_success / float(max(1, successes)),
        "path_stretch": stretch_sum / float(max(1, successes)),  # pasos / óptimo (1.0 = perfecto)
        "causes": {k: int(causes.get(k, 0)) for k in ("reached", "timeout", "loop", "other")},
        "fail_idx": fail_idx,
    }
