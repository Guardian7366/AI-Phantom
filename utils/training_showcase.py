# utils/training_showcase.py
"""
Partida de demostración de la pantalla TRAINING.

Mientras el entrenador (otro hilo) aprende, aquí se ve al fantasma con el modelo
MÁS RECIENTE perseguir a la "persona" en laberintos del mismo tipo que el
currículo está usando en ese momento. Es solo una vista: no alimenta al
entrenamiento ni toca sus datos.

Sin pygame propio: dibuja a través de utils.maze_visuals.MazeVisuals (los mismos
sprites HD del juego) y recibe el tiempo como parámetro, así se puede probar sin ventana.
"""
from __future__ import annotations

import random
from typing import Optional, Tuple

import numpy as np
import torch

from ai_phantom.agents.ppo import Policy
from ai_phantom.envs.maze import MazeEnv
from ai_phantom.envs.maze.curriculum import apply_stage
from ai_phantom.training import DaggerTrainer, make_env_cfg

Pos = Tuple[int, int]


class TrainingShowcase:
    MAX_STEPS = 90          # una persecución más larga que esto se cuenta como "perdida"
    CATCH_PAUSE_MS = 1000
    LOST_PAUSE_MS = 700

    def __init__(self, trainer: DaggerTrainer, visuals, seed: Optional[int] = None):
        self.trainer = trainer
        self.visuals = visuals
        cfg = make_env_cfg(trainer.cfg.dist_channel, trainer.cfg.size)
        self.env = MazeEnv(cfg, seed=0)
        self._rng = random.Random(seed)

        self.policy: Optional[Policy] = None
        self._model_version = -1

        self.state = "idle"          # running | caught | lost
        self.episodes = 0
        self.caught = 0
        self.lost = 0
        self.steps = 0
        self.stage_name = "-"
        self.last_action = "idle"
        self._obs: Optional[np.ndarray] = None
        self._next_ms = 0
        self._resume_ms = 0

    # ------------------------------------------------------------------
    def _sync_model(self) -> None:
        model, ver = self.trainer.model_snapshot()
        if model is not None and ver != self._model_version:
            self._model_version = ver
            self.policy = Policy(model=model, enable_action_mask=True, nan_repl=0.0, fallback_action=0)

    def _pick_stage(self):
        tr = self.trainer
        if tr.cfg.curriculum:
            st = tr.sampler.stages[tr.sampler.pick(tr.current_progress())]
            return st
        return None

    def new_episode(self, now_ms: int) -> None:
        self._sync_model()
        seed = self._rng.randint(0, 999_999)
        st = self._pick_stage()
        if st is not None:
            apply_stage(self.env.cfg, st)
            self.stage_name = st.name
            wp = st.wall_prob
        else:
            self.env.cfg.maze_generator = "noise"
            self.stage_name = "noise"
            wp = 0.18
        self.env.rebuild_walls(seed=seed, wall_prob=wp)
        self._obs, _ = self.env.reset(seed=seed, phase=1)
        self.steps = 0
        self.state = "running"
        self.last_action = "idle"
        self.episodes += 1
        self.visuals.reset(self.env.walls, tuple(self.env.agent), seed=seed)
        self.visuals.ghost_mode = None
        self.visuals.player_mode = None
        self.visuals.on_player_placed(tuple(self.env.goal))
        self._next_ms = now_ms + 600   # un respiro para ver aparecer el laberinto

    # ------------------------------------------------------------------
    def update(self, now_ms: int, step_ms: int) -> None:
        """Avanza la demostración; llamar una vez por cuadro (no mientras está en pausa)."""
        if self.state == "idle":
            self.new_episode(now_ms)
            return
        if self.state in ("caught", "lost"):
            if now_ms >= self._resume_ms:
                self.new_episode(now_ms)
            return
        if now_ms < self._next_ms:
            return
        self._next_ms = now_ms + step_ms
        self._sync_model()
        if self.policy is None or self._obs is None:
            return

        prev = tuple(int(x) for x in self.env.agent)
        obs_t = torch.from_numpy(self._obs).unsqueeze(0).float()
        with torch.no_grad():
            action = int(self.policy.act(obs_t, deterministic=True).action.item())
        self._obs, _r, done, info = self.env.step(action)
        self.steps += 1
        new = tuple(int(x) for x in self.env.agent)
        self.visuals.on_ghost_step(prev, new, action, step_ms)
        self.last_action = ("up", "down", "left", "right")[action]

        if bool(info.get("reached", False)):
            self.state = "caught"
            self.caught += 1
            self.visuals.on_catch(tuple(self.env.goal))
            self._resume_ms = now_ms + self.CATCH_PAUSE_MS
        elif done or self.steps >= self.MAX_STEPS:
            self.state = "lost"
            self.lost += 1
            self._resume_ms = now_ms + self.LOST_PAUSE_MS

    @property
    def walls(self) -> np.ndarray:
        return self.env.walls
