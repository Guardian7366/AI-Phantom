# ai_phantom/training/dagger_v2.py
"""
Entrenador del fantasma v2 (DAgger + red convolucional recurrente), reutilizable.

Lo usan dos cosas, con exactamente la misma lógica:
  - scripts/train_v2.py (línea de comandos)
  - utils/maze_train.py (pantalla de entrenamiento del juego, en un hilo)

La red maneja (con algo de exploración) y el BFS etiqueta la acción óptima en
CADA estado visitado, incluidos los estados después de un error. Así aprende a
recuperarse. Etiquetas suaves, 8 simetrías de la grilla y valor auxiliar.

Currículo de laberintos (punto 4): con `curriculum=True` el tipo de mapa sube de
complejidad con el tiempo de entrenamiento (ai_phantom/envs/maze/curriculum.py):
ruido → laberintos abiertos con ciclos → laberintos casi perfectos con callejones.
Siempre se re-muestrean etapas anteriores para no olvidarlas.

Este módulo no depende de pygame. El estado visible (`status_snapshot`) y el
modelo del momento (`model_snapshot`) se pueden leer desde otro hilo.
"""
from __future__ import annotations

import copy
import math
import os
import random
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ai_phantom.agents.ppo.action_mask import mask_invalid_actions
from ai_phantom.agents.ppo.factory import arch_from_extra, arch_of, build_model
from ai_phantom.agents.ppo.recurrent_model import RecurrentConvActorCritic
from ai_phantom.core import RunLogger, save_checkpoint, set_global_seed
from ai_phantom.envs.maze import MazeConfig, MazeEnv
from ai_phantom.envs.maze.curriculum import DEFAULT_MAZE_CURRICULUM, MazeStage, apply_stage
from ai_phantom.eval import evaluate_cases, load_or_build_set

TRAIN_SEED_BASE = 50_000_000   # lejos de los seeds de los sets congelados (5M-18M)

ACTIONS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}


# ------------------------------------------------------------------
# Entorno
# ------------------------------------------------------------------
def make_env_cfg(dist_channel: bool = False, size: int = 12) -> MazeConfig:
    return MazeConfig(
        height=size, width=size, use_walls=True, wall_prob=0.18, max_steps=256, min_manhattan=6,
        step_penalty=-0.01, wall_bump_penalty=-0.02, goal_reward=1.0,
        include_goal=True, include_visited=True, include_step_channel=True,
        include_dist_channel=bool(dist_channel), dist_invert=True, dist_clip=64,
        use_potential_shaping=True, potential_gamma=0.99, potential_coef=0.05, potential_clip=0.10,
        enable_loop_detection=True, loop_window=16, loop_cycle_len=4, stagnation_steps=10,
        # Para recolectar datos NO cortamos por loops: queremos etiquetar esos estados
        terminate_on_loop=False, loop_terminate_hits=999_999,
    )


# ------------------------------------------------------------------
# Simetrías: permutación de acciones para cada (k giros, reflejo)
# ------------------------------------------------------------------
def _transform(x: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    if flip:
        x = torch.flip(x, dims=(-1,))
    return torch.rot90(x, k, dims=(-2, -1)) if k else x


def _action_perm(k: int, flip: bool) -> List[int]:
    """perm[a] = acción equivalente a 'a' después de transformar la grilla."""
    n = 5
    perm = []
    for _a, (dr, dc) in ACTIONS.items():
        g = torch.zeros(1, 1, n, n)
        g[0, 0, 2, 2] = 1.0
        g[0, 0, 2 + dr, 2 + dc] = 2.0
        t = _transform(g, k, flip)[0, 0]
        (r0, c0) = [int(v) for v in (t == 1.0).nonzero()[0]]
        (r1, c1) = [int(v) for v in (t == 2.0).nonzero()[0]]
        d = (r1 - r0, c1 - c0)
        perm.append([b for b, v in ACTIONS.items() if v == d][0])
    return perm


SYMS: List[Tuple[int, bool, List[int]]] = [(k, f, _action_perm(k, f)) for k in range(4) for f in (False, True)]


def augment(x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    k, flip, perm = random.choice(SYMS)
    x2 = _transform(x, k, flip)
    y2 = torch.zeros_like(y)
    y2[:, perm] = y          # la prob de la acción a pasa a la acción perm[a]
    return x2.contiguous(), y2


# ------------------------------------------------------------------
# Maestro (BFS ya calculado en env._dist_map) y replay
# ------------------------------------------------------------------
def teacher_soft_label(env: MazeEnv) -> np.ndarray:
    dm = env._dist_map
    r, c = env.agent
    d0 = int(dm[r, c])
    y = np.zeros(4, dtype=np.float32)
    for a, (dr, dc) in ACTIONS.items():
        nr, nc = r + dr, c + dc
        if 0 <= nr < env.cfg.height and 0 <= nc < env.cfg.width and not env.walls[nr, nc]:
            if int(dm[nr, nc]) == d0 - 1:
                y[a] = 1.0
    s = y.sum()
    return y / s if s > 0 else y


def random_valid_action(env: MazeEnv) -> int:
    r, c = env.agent
    valid = [a for a, (dr, dc) in ACTIONS.items()
             if 0 <= r + dr < env.cfg.height and 0 <= c + dc < env.cfg.width and not env.walls[r + dr, c + dc]]
    return random.choice(valid) if valid else 0


class Replay:
    def __init__(self, cap: int, obs_shape):
        self.cap = int(cap)
        self.obs = np.zeros((self.cap, *obs_shape), dtype=np.float16)
        self.y = np.zeros((self.cap, 4), dtype=np.float32)
        self.v = np.zeros((self.cap,), dtype=np.float32)
        self.n = 0
        self.i = 0

    def add(self, obs, y, v):
        self.obs[self.i] = obs
        self.y[self.i] = y
        self.v[self.i] = v
        self.i = (self.i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, b: int):
        idx = np.random.randint(0, self.n, size=b)
        return (torch.from_numpy(self.obs[idx].astype(np.float32)),
                torch.from_numpy(self.y[idx]), torch.from_numpy(self.v[idx]))


# ------------------------------------------------------------------
# Currículo de laberintos para el entrenamiento
# ------------------------------------------------------------------
class StageSampler:
    """
    Elige la etapa del currículo para cada episodio nuevo.

    La etapa "actual" avanza con el progreso de la sesión (0..1) desde
    `start`; el 30 % de los episodios repasa una etapa anterior al azar para
    no olvidar lo ya aprendido (p. ej. el ruido, donde el fantasma ya es casi perfecto).
    """

    def __init__(self, stages: Sequence[MazeStage] = DEFAULT_MAZE_CURRICULUM, start: int = 0, review: float = 0.3):
        self.stages = list(stages)
        self.start = int(max(0, min(start, len(self.stages) - 1)))
        self.review = float(review)

    def current_index(self, progress: float) -> int:
        span = len(self.stages) - self.start
        return self.start + min(span - 1, int(max(0.0, min(1.0, progress)) * span))

    def pick(self, progress: float) -> int:
        cur = self.current_index(progress)
        if cur > 0 and random.random() < self.review:
            return random.randint(0, cur - 1)
        return cur


# ------------------------------------------------------------------
# Configuración y estado
# ------------------------------------------------------------------
@dataclass
class DaggerConfig:
    out: str
    init: Optional[str] = None            # checkpoint v2 para continuar
    minutes: float = 60.0                 # tiempo ACTIVO (la pausa no cuenta)
    dist_channel: bool = False
    size: int = 12
    width: int = 32
    train_iters: Tuple[int, int] = (20, 32)
    test_iters: int = 40
    n_envs: int = 128
    steps_per_round: int = 48
    updates_per_round: int = 60
    batch: int = 256
    lr: float = 2e-3
    beta_rounds: int = 8                  # rondas hasta que el maestro deja de manejar
    beta_start: float = 1.0               # prob. inicial de que el maestro maneje (<1 al continuar)
    eps: float = 0.08                     # prob. de acción aleatoria al recolectar
    eval_every: int = 4
    eval_strict: bool = True              # además del modo juego, evalúa el criterio estricto (solo se registra)
    replay: int = 300_000
    seed: int = 1
    maze_frac: Tuple[float, float] = (0.0, 0.0)   # (modo sin currículo) fracción de laberintos procedurales
    curriculum: bool = False              # currículo por complejidad (curriculum.py)
    curriculum_start: int = 0
    val_sets: Tuple[str, ...] = ("val_v1",)
    guard: bool = False                   # mide el init antes y solo guarda si lo supera
    val_cases: Optional[int] = None       # limita los casos por set (solo pruebas rápidas); None = set completo
    log_runs: bool = True
    verbose: bool = True


@dataclass
class TrainStatus:
    phase: str = "init"                   # init | baseline | collect | train | validate | done | error
    message: str = ""
    round: int = 0
    updates: int = 0
    beta: float = 1.0
    lr: float = 0.0
    pi_loss: float = 0.0
    train_acc: float = 0.0
    replay_n: int = 0
    replay_cap: int = 0
    minutes: float = 0.0
    total_minutes: float = 0.0
    params: int = 0
    stage_index: int = -1
    stage_name: str = "-"
    n_stages: int = 0
    # Evaluación fija (modo juego)
    val: Dict[str, float] = field(default_factory=dict)       # set -> SR de la última evaluación
    val_mean: float = -1.0
    val_stretch: float = -1.0
    baseline_mean: float = -1.0           # del checkpoint inicial (si guard)
    best_mean: float = -1.0
    best_stretch: float = -1.0
    saved: bool = False                   # ¿se escribió el checkpoint en esta sesión?
    save_count: int = 0
    history: List[Dict[str, float]] = field(default_factory=list)   # una fila por ronda
    val_history: List[Tuple[int, float]] = field(default_factory=list)  # (ronda, SR medio)
    error: Optional[str] = None
    finished: bool = False


class DaggerTrainer:
    def __init__(self, cfg: DaggerConfig):
        self.cfg = cfg
        self._lock = threading.Lock()
        self._status = TrainStatus(total_minutes=float(cfg.minutes), replay_cap=int(cfg.replay),
                                   n_stages=len(DEFAULT_MAZE_CURRICULUM))
        self._snapshot: Optional[torch.nn.Module] = None
        self._snapshot_version = 0
        self._stop = threading.Event()
        self._final_eval = True
        self._pause = threading.Event()   # set = en pausa
        self._paused_total = 0.0
        self._pause_t = 0.0
        self._val_t = 0.0        # >0 mientras se valida (esa espera no cuenta como tiempo de entrenamiento)
        self._t0 = 0.0
        self.sampler = StageSampler(DEFAULT_MAZE_CURRICULUM, start=cfg.curriculum_start)

    # ------------------------- control externo -------------------------
    def request_stop(self, final_eval: bool = True) -> None:
        self._final_eval = bool(final_eval)
        self._stop.set()

    def set_paused(self, paused: bool) -> None:
        if self._val_t:
            return          # mientras valida no se puede pausar (la validación no se interrumpe)
        if paused and not self._pause.is_set():
            self._pause_t = time.time()
            self._pause.set()
        elif not paused and self._pause.is_set():
            self._paused_total += time.time() - self._pause_t
            self._pause.clear()

    @property
    def paused(self) -> bool:
        return self._pause.is_set()

    def status_snapshot(self) -> TrainStatus:
        with self._lock:
            s = self._status
            snap = replace(s, val=dict(s.val), history=list(s.history), val_history=list(s.val_history))
        if self.cfg.curriculum and snap.phase in ("collect", "train", "validate"):
            # la etapa avanza con el tiempo; no esperamos a la siguiente ronda para mostrarla
            snap.stage_index = self.sampler.current_index(self.current_progress())
            snap.stage_name = self.sampler.stages[snap.stage_index].name
        return snap

    def model_snapshot(self) -> Tuple[Optional[torch.nn.Module], int]:
        """(copia congelada del modelo del último checkpoint de ronda, versión)."""
        with self._lock:
            return self._snapshot, self._snapshot_version

    def current_progress(self) -> float:
        """Progreso de la sesión 0..1 (tiempo activo), para el currículo."""
        return min(1.0, self._elapsed_min() / max(1e-9, self.cfg.minutes))

    def _set(self, **kw: Any) -> None:
        with self._lock:
            for k, v in kw.items():
                setattr(self._status, k, v)

    def _say(self, msg: str) -> None:
        if self.cfg.verbose:
            print(msg, flush=True)

    # ------------------------- tiempo activo -------------------------
    def _elapsed_min(self) -> float:
        if not self._t0:
            return 0.0
        if self._pause.is_set():
            now = self._pause_t
        elif self._val_t:
            now = self._val_t
        else:
            now = time.time()
        return max(0.0, (now - self._t0 - self._paused_total) / 60.0)

    def elapsed_minutes(self) -> float:
        """Tiempo ACTIVO de entrenamiento (sin pausas ni la medición de la línea base)."""
        return self._elapsed_min()

    def _wait_if_paused(self) -> None:
        while self._pause.is_set() and not self._stop.is_set():
            time.sleep(0.05)

    # ------------------------- construcción -------------------------
    def _build_model(self, obs_shape) -> torch.nn.Module:
        cfg = self.cfg
        if cfg.init:
            payload = torch.load(cfg.init, map_location="cpu", weights_only=False)
            arch, arch_cfg = arch_from_extra(payload.get("extra"))
            if arch != RecurrentConvActorCritic.arch_name:
                raise ValueError(f"{cfg.init} no es un checkpoint v2 (arch={arch})")
            model = build_model(arch, obs_shape, **arch_cfg)
            model.load_state_dict(payload["model_state"])
            return model
        return RecurrentConvActorCritic(obs_shape, width=cfg.width, train_iters=tuple(cfg.train_iters),
                                        test_iters=cfg.test_iters)

    def _publish_snapshot(self, model: torch.nn.Module) -> None:
        snap = copy.deepcopy(model).cpu().eval()
        for p in snap.parameters():
            p.requires_grad_(False)
        with self._lock:
            self._snapshot = snap
            self._snapshot_version += 1

    def _eval_vals(self, model, val_sets, env_cfg) -> Tuple[Dict[str, float], float, float, Dict[str, Any]]:
        res_game, res_strict = [], []
        per_set: Dict[str, float] = {}
        for fs_ in val_sets:
            res_game.append(evaluate_cases(model, fs_, env_cfg, mode="game", max_cases=self.cfg.val_cases))
            per_set[fs_.name] = res_game[-1]["sr"]
            if self.cfg.eval_strict:
                res_strict.append(evaluate_cases(model, fs_, env_cfg, mode="strict", max_cases=self.cfg.val_cases))
        sr_mean = float(np.mean([r["sr"] for r in res_game]))
        st_mean = float(np.mean([r["path_stretch"] for r in res_game]))
        extra = {
            "games": res_game, "stricts": res_strict,
            "strict_mean": float(np.mean([r["sr"] for r in res_strict])) if res_strict else None,
        }
        return per_set, sr_mean, st_mean, extra

    # ------------------------- bucle principal -------------------------
    def run(self) -> TrainStatus:
        try:
            self._run()
        except Exception as e:  # el hilo de la UI muestra el error
            import traceback
            traceback.print_exc()
            self._set(phase="error", error=f"{type(e).__name__}: {e}", finished=True,
                      message="Error durante el entrenamiento")
        return self.status_snapshot()

    def _run(self) -> None:
        cfg = self.cfg
        set_global_seed(cfg.seed)
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.set_num_threads(max(1, os.cpu_count() or 1))

        env_cfg = make_env_cfg(cfg.dist_channel, cfg.size)
        # Cada entorno con su propia copia del cfg (el generador de laberintos cambia por episodio)
        envs = [MazeEnv(MazeConfig(**dict(env_cfg.__dict__)), seed=cfg.seed * 1000 + i) for i in range(cfg.n_envs)]
        maze_counter = [0]
        maze_prob = [float(cfg.maze_frac[0])]
        self._t0 = time.time()
        self._paused_total = 0.0

        def new_episode(env: MazeEnv) -> np.ndarray:
            k = TRAIN_SEED_BASE + cfg.seed * 10_000_000 + maze_counter[0]
            maze_counter[0] += 1
            if cfg.curriculum:
                st = self.sampler.stages[self.sampler.pick(self.current_progress())]
                apply_stage(env.cfg, st)
                wp = st.wall_prob + (random.uniform(-0.03, 0.03) if st.generator == "noise" else 0.0)
            else:
                wp = random.uniform(0.08, 0.22)
                if random.random() < maze_prob[0]:
                    # Laberinto procedural: generador, ciclos (braid) y salitas variados.
                    env.cfg.maze_generator = random.choice(["mix", "mix", "backtracker", "prim", "wilson"])
                    env.cfg.maze_braid = random.choice([0.0, 0.1, 0.25, 0.5])
                    env.cfg.maze_rooms = random.choice([0, 0, 1, 2])
                else:
                    env.cfg.maze_generator = "noise"
                    env.cfg.maze_braid = 0.0
                    env.cfg.maze_rooms = 0
            env.rebuild_walls(seed=k, wall_prob=wp)
            obs, _ = env.reset(seed=k, phase=1)
            return obs

        self._set(phase="init", message="Preparando entornos")
        obs = np.stack([new_episode(e) for e in envs])
        obs_shape = tuple(obs.shape[1:])

        model = self._build_model(obs_shape)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        n_params = sum(p.numel() for p in model.parameters())
        self._set(params=n_params)
        self._publish_snapshot(model)    # el showcase de la UI ya puede jugar con el modelo inicial

        val_sets = [load_or_build_set(n) for n in cfg.val_sets]
        run_name = os.path.splitext(os.path.basename(cfg.out))[0] + time.strftime("_%Y%m%d_%H%M%S")
        logger = RunLogger.create(base_dir="results/runs", run_name=run_name) if cfg.log_runs else None
        replay = Replay(cfg.replay, obs_shape)
        arch, arch_cfg = arch_of(model)
        self._say(f"v2 | dist_channel={cfg.dist_channel} obs={obs_shape} params={n_params} "
                  f"curriculum={cfg.curriculum} init={cfg.init}")

        # Línea base: el checkpoint con el que arrancamos. Solo se sobrescribe si se supera.
        best = (-1.0, 1e9)
        if cfg.guard and cfg.init:
            self._set(phase="baseline", message="Midiendo el checkpoint actual (línea base)")
            per_set, sr_mean, st_mean, _ = self._eval_vals(model, val_sets, env_cfg)
            best = (sr_mean, st_mean)
            self._set(baseline_mean=sr_mean, best_mean=sr_mean, best_stretch=st_mean, val=per_set,
                      val_mean=sr_mean, val_stretch=st_mean)
            self._say(f"   BASE " + " ".join(f"{k}={v:.4f}" for k, v in per_set.items()) + f" mean={sr_mean:.4f}")
            # la línea base no cuenta como tiempo de entrenamiento
            self._t0 = time.time()
            self._paused_total = 0.0

        rnd = 0
        total_updates = 0
        last_eval_round = 0
        saved_any = False
        n_stages = len(self.sampler.stages)

        def maybe_validate() -> None:
            nonlocal best, saved_any, last_eval_round
            self._set(phase="validate", message="Validando en conjuntos congelados")
            self._val_t = time.time()
            try:
                per_set, sr_mean, st_mean, ex = self._eval_vals(model, val_sets, env_cfg)
            finally:
                self._paused_total += time.time() - self._val_t   # validar no gasta el tiempo de la sesión
                self._val_t = 0.0
            last_eval_round = rnd
            if logger:
                for r in ex["games"]:
                    logger.log({"kind": "val_fixed", "set": r["set"], "round": rnd, "updates": total_updates,
                                "sr_game": r["sr"], "ci_low": r["ci_low"], "path_stretch": r["path_stretch"],
                                "cause_timeout": r["causes"]["timeout"]})
            with self._lock:
                self._status.val = per_set
                self._status.val_mean = sr_mean
                self._status.val_stretch = st_mean
                self._status.val_history.append((rnd, sr_mean))
            parts = " | ".join(f"{k}: game={v:.4f}" for k, v in per_set.items())
            strict = f" strict={ex['strict_mean']:.4f}" if ex["strict_mean"] is not None else ""
            self._say(f"   VAL {parts} | mean_game={sr_mean:.4f}{strict}")
            if (sr_mean, -st_mean) > (best[0], -best[1]):
                best = (sr_mean, st_mean)
                save_checkpoint(
                    cfg.out, model=model, optimizer=opt, save_rng=False,
                    extra={
                        "phase": 1, "arch": arch, "arch_cfg": arch_cfg, "obs_shape": obs_shape,
                        "env_cfg": env_cfg.__dict__, "trainer": "dagger_v2",
                        "dist_channel": bool(cfg.dist_channel),
                        "best_val_fixed_sr": sr_mean,
                        "val_strict_sr": ex["strict_mean"] if ex["strict_mean"] is not None else -1.0,
                        "final_stop_sr_ppo": sr_mean,  # usado por el juego para el dist_cap
                        "val_sets": list(cfg.val_sets), "maze_frac": list(cfg.maze_frac),
                        "curriculum": bool(cfg.curriculum), "curriculum_start": int(cfg.curriculum_start),
                        "round": rnd, "updates": total_updates,
                    },
                )
                saved_any = True
                with self._lock:
                    self._status.saved = True
                    self._status.save_count += 1
                    self._status.best_mean, self._status.best_stretch = best
                self._say(f"   ✅ BEST -> {cfg.out}")

        while self._elapsed_min() < cfg.minutes and not self._stop.is_set():
            rnd += 1
            beta = max(0.0, cfg.beta_start * (1.0 - (rnd - 1) / float(max(1, cfg.beta_rounds))))
            frac = self.current_progress()
            maze_prob[0] = cfg.maze_frac[0] + (cfg.maze_frac[1] - cfg.maze_frac[0]) * frac
            si = self.sampler.current_index(frac) if cfg.curriculum else -1
            self._set(
                round=rnd, beta=beta, stage_index=si,
                stage_name=(self.sampler.stages[si].name if si >= 0 else f"mezcla {maze_prob[0]:.0%} laberintos"),
                n_stages=n_stages if cfg.curriculum else 0,
            )

            # ---------- Recolección (DAgger) ----------
            self._set(phase="collect", message="Recolectando experiencia: la red maneja, el BFS etiqueta")
            model.eval()
            with torch.no_grad():
                for _ in range(cfg.steps_per_round):
                    if self._stop.is_set():
                        break
                    self._wait_if_paused()
                    ot = torch.from_numpy(obs)
                    logits, _ = model(ot)
                    logits = mask_invalid_actions(ot, logits)
                    student = logits.argmax(dim=1).numpy()
                    for i, env in enumerate(envs):
                        y = teacher_soft_label(env)
                        v = 0.99 ** float(env._dist_map[env.agent])
                        replay.add(obs[i], y, v)
                        u = random.random()
                        if u < cfg.eps:
                            a = random_valid_action(env)
                        elif u < cfg.eps + (1 - cfg.eps) * beta:
                            a = int(np.random.choice(4, p=y))
                        else:
                            a = int(student[i])
                        o2, _r, done, _info = env.step(a)
                        # cortamos episodios largos para no llenar el replay de un solo laberinto
                        if done or env.t >= 96:
                            o2 = new_episode(env)
                        obs[i] = o2
            self._set(replay_n=replay.n, minutes=self._elapsed_min())
            if self._stop.is_set():
                rnd -= 1
                break

            # ---------- Entrenamiento supervisado ----------
            self._set(phase="train", message="Aprendiendo de las etiquetas del BFS")
            model.train()
            lr = cfg.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, self._elapsed_min() / cfg.minutes))))
            for g in opt.param_groups:
                g["lr"] = lr
            loss_sum = acc_sum = 0.0
            n_done = 0
            for _ in range(cfg.updates_per_round):
                if self._stop.is_set():
                    break
                self._wait_if_paused()
                x, y, v = replay.sample(cfg.batch)
                x, y = augment(x, y)
                logits, value = model(x)
                logits = mask_invalid_actions(x, logits)
                logp = torch.log_softmax(logits.masked_fill(torch.isinf(logits), -1e9), dim=1)
                pi_loss = -(y * logp).sum(dim=1).mean()
                v_loss = F.mse_loss(value, v)
                loss = pi_loss + 0.25 * v_loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total_updates += 1
                n_done += 1
                loss_sum += float(pi_loss.detach())
                acc_sum += float((y.gather(1, logits.argmax(1, keepdim=True)) > 0).float().mean())
                if n_done % 5 == 0:
                    # métricas en vivo para la UI (la ronda completa tarda decenas de segundos)
                    with self._lock:
                        self._status.updates = total_updates
                        self._status.pi_loss = loss_sum / n_done
                        self._status.train_acc = acc_sum / n_done
                if n_done % 15 == 0:
                    self._publish_snapshot(model)
            if n_done == 0:
                rnd -= 1
                break

            row = {
                "kind": "round", "round": rnd, "updates": total_updates, "beta": beta, "lr": lr,
                "replay": replay.n, "pi_loss": loss_sum / n_done, "train_acc": acc_sum / n_done,
                "minutes": self._elapsed_min(), "stage": si,
            }
            if logger:
                logger.log(row)
            with self._lock:
                st = self._status
                st.lr, st.pi_loss, st.train_acc = lr, row["pi_loss"], row["train_acc"]
                st.minutes = row["minutes"]
                st.updates = total_updates
                st.history.append({"round": rnd, "loss": row["pi_loss"], "acc": row["train_acc"]})
            self._publish_snapshot(model)
            self._say(f"[R{rnd:03d}] upd={total_updates} beta={beta:.2f} replay={replay.n} "
                      f"loss={row['pi_loss']:.4f} acc={row['train_acc']:.4f} lr={lr:.2e} "
                      f"t={row['minutes']:.1f}m stage={self._status.stage_name}")

            # ---------- Evaluación (modo juego; BEST = promedio de los val-sets) ----------
            if rnd % cfg.eval_every == 0 and not self._stop.is_set():
                maybe_validate()

        # Evaluación final: lo aprendido desde la última validación también cuenta.
        if rnd > last_eval_round and (not self._stop.is_set() or self._final_eval):
            maybe_validate()

        if logger:
            logger.close()
        msg = "Mejor checkpoint guardado" if saved_any else "Sin mejora: se conserva el checkpoint anterior"
        self._set(phase="done", finished=True, message=msg, minutes=self._elapsed_min())
        self._say(f"Done. rounds={rnd} updates={total_updates} best_val={best} saved={saved_any}")
