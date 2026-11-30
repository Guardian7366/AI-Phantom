# scripts/train_v2.py
"""
Entrenamiento del fantasma v2 (puntos 2 y 3):

  Red convolucional recurrente (RecurrentConvActorCritic) entrenada con DAgger:
  la red maneja (con algo de exploración) y el BFS etiqueta la acción óptima
  en CADA estado visitado, incluidos los estados después de un error. Así
  aprende a recuperarse (la BC vieja solo veía el camino perfecto).

  - Etiquetas suaves: si hay varias acciones óptimas, todas reciben peso.
  - Aumentación con las 8 simetrías de la grilla (giros/reflejos + reasignar acciones).
  - Valor auxiliar: 0.99^distancia (sirve como arranque para PPO).
  - Mejor checkpoint elegido por val_v1 (modo juego); holdout nunca se usa aquí.

Variantes:
  --dist-channel     (B) la red ve el canal de distancia BFS
  (por defecto)      (C) SIN canal BFS: tiene que planificar sola

Uso:
  python -m scripts.train_v2 --out results/checkpoints/v2/ghost_v2_nobfs.pt --minutes 60
"""
from __future__ import annotations

import argparse
import math
import os
import random
import time
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ai_phantom.agents.ppo.action_mask import mask_invalid_actions
from ai_phantom.agents.ppo.factory import arch_of
from ai_phantom.agents.ppo.recurrent_model import RecurrentConvActorCritic
from ai_phantom.core import RunLogger, save_checkpoint, set_global_seed
from ai_phantom.envs.maze import MazeConfig, MazeEnv
from ai_phantom.eval import evaluate_cases, load_or_build_set

TRAIN_SEED_BASE = 50_000_000   # lejos de los seeds de los sets congelados (5M-12M)


def make_env_cfg(dist_channel: bool, size: int = 12) -> MazeConfig:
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
ACTIONS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}


def _transform(x: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    if flip:
        x = torch.flip(x, dims=(-1,))
    return torch.rot90(x, k, dims=(-2, -1)) if k else x


def _action_perm(k: int, flip: bool) -> List[int]:
    """perm[a] = acción equivalente a 'a' después de transformar la grilla."""
    n = 5
    perm = []
    for a, (dr, dc) in ACTIONS.items():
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
# Etiquetas del maestro (BFS ya calculado en env._dist_map)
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dist-channel", action="store_true", help="variante B (ve el canal BFS)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=60.0)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--train-iters", type=int, nargs=2, default=[20, 32])
    ap.add_argument("--test-iters", type=int, default=40)
    ap.add_argument("--n-envs", type=int, default=128)
    ap.add_argument("--steps-per-round", type=int, default=48)
    ap.add_argument("--updates-per-round", type=int, default=60)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--beta-rounds", type=int, default=8, help="rondas hasta que el maestro deja de manejar")
    ap.add_argument("--eps", type=float, default=0.08, help="prob de acción aleatoria al recolectar")
    ap.add_argument("--eval-every", type=int, default=4)
    ap.add_argument("--replay", type=int, default=300_000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--init", default=None, help="checkpoint v2 para continuar")
    ap.add_argument("--beta-start", type=float, default=1.0, help="prob inicial de que el maestro maneje (usar <1 al continuar)")
    ap.add_argument("--maze-frac", type=float, nargs=2, default=[0.0, 0.0],
                    help="fracción de episodios con laberintos procedurales (inicio, fin) a lo largo del tiempo")
    ap.add_argument("--val-sets", nargs="+", default=["val_v1"], help="sets de validación; BEST usa el promedio")
    args = ap.parse_args()

    set_global_seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    cfg = make_env_cfg(args.dist_channel)
    # Cada entorno con su propia copia del cfg (el generador de laberintos cambia por episodio)
    envs = [MazeEnv(MazeConfig(**dict(cfg.__dict__)), seed=args.seed * 1000 + i) for i in range(args.n_envs)]
    maze_counter = [0]

    maze_prob = [float(args.maze_frac[0])]

    def new_episode(env: MazeEnv) -> np.ndarray:
        k = TRAIN_SEED_BASE + args.seed * 10_000_000 + maze_counter[0]
        maze_counter[0] += 1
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

    obs = np.stack([new_episode(e) for e in envs])
    obs_shape = tuple(obs.shape[1:])

    model = RecurrentConvActorCritic(
        obs_shape, width=args.width, train_iters=tuple(args.train_iters), test_iters=args.test_iters
    )
    if args.init:
        payload = torch.load(args.init, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model_state"])
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    val_sets = [load_or_build_set(n) for n in args.val_sets]
    run_name = os.path.splitext(os.path.basename(args.out))[0] + time.strftime("_%Y%m%d_%H%M%S")
    logger = RunLogger.create(base_dir="results/runs", run_name=run_name)
    replay = Replay(args.replay, obs_shape)

    best = (-1.0, 1e9)
    t0 = time.time()
    rnd = 0
    total_updates = 0
    arch, arch_cfg = arch_of(model)
    print(f"v2 | dist_channel={args.dist_channel} obs={obs_shape} params={sum(p.numel() for p in model.parameters())}")

    while (time.time() - t0) / 60.0 < args.minutes:
        rnd += 1
        beta = max(0.0, args.beta_start * (1.0 - (rnd - 1) / float(max(1, args.beta_rounds))))
        frac = (time.time() - t0) / 60.0 / args.minutes
        maze_prob[0] = args.maze_frac[0] + (args.maze_frac[1] - args.maze_frac[0]) * min(1.0, frac)

        # ---------- Recolección (DAgger) ----------
        model.eval()
        n_teacher = 0
        with torch.no_grad():
            for _ in range(args.steps_per_round):
                ot = torch.from_numpy(obs)
                logits, _ = model(ot)
                logits = mask_invalid_actions(ot, logits)
                student = logits.argmax(dim=1).numpy()
                for i, env in enumerate(envs):
                    y = teacher_soft_label(env)
                    v = 0.99 ** float(env._dist_map[env.agent])
                    replay.add(obs[i], y, v)
                    u = random.random()
                    if u < args.eps:
                        a = random_valid_action(env)
                    elif u < args.eps + (1 - args.eps) * beta:
                        a = int(np.random.choice(4, p=y)); n_teacher += 1
                    else:
                        a = int(student[i])
                    o2, _r, done, _info = env.step(a)
                    # cortamos episodios largos para no llenar el replay de un solo laberinto
                    if done or env.t >= 96:
                        o2 = new_episode(env)
                    obs[i] = o2

        # ---------- Entrenamiento supervisado ----------
        model.train()
        lr = args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, (time.time() - t0) / 60.0 / args.minutes))))
        for g in opt.param_groups:
            g["lr"] = lr
        loss_sum = acc_sum = 0.0
        for _ in range(args.updates_per_round):
            x, y, v = replay.sample(args.batch)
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
            loss_sum += float(pi_loss.detach())
            acc_sum += float((y.gather(1, logits.argmax(1, keepdim=True)) > 0).float().mean())

        row = {
            "kind": "round", "round": rnd, "updates": total_updates, "beta": beta, "lr": lr,
            "replay": replay.n, "pi_loss": loss_sum / args.updates_per_round,
            "train_acc": acc_sum / args.updates_per_round, "minutes": (time.time() - t0) / 60.0,
        }
        logger.log(row)
        print(f"[R{rnd:03d}] upd={total_updates} beta={beta:.2f} replay={replay.n} "
              f"loss={row['pi_loss']:.4f} acc={row['train_acc']:.4f} lr={lr:.2e} t={row['minutes']:.1f}m", flush=True)

        # ---------- Evaluación (modo juego en todos los val-sets; BEST = promedio) ----------
        if rnd % args.eval_every == 0:
            rs_game, rs_strict, parts = [], [], []
            for fs_ in val_sets:
                r = evaluate_cases(model, fs_, cfg, mode="game")
                rs = evaluate_cases(model, fs_, cfg, mode="strict")
                rs_game.append(r); rs_strict.append(rs)
                parts.append(f"{fs_.name}: game={r['sr']:.4f} strict={rs['sr']:.4f} stretch={r['path_stretch']:.3f}")
                logger.log({"kind": "val_fixed", "set": fs_.name, "round": rnd, "updates": total_updates,
                            "sr_game": r["sr"], "ci_low": r["ci_low"], "sr_strict": rs["sr"],
                            "path_stretch": r["path_stretch"], "cause_timeout": r["causes"]["timeout"]})
            sr_mean = float(np.mean([r["sr"] for r in rs_game]))
            st_mean = float(np.mean([r["path_stretch"] for r in rs_game]))
            print(f"   VAL " + " | ".join(parts) + f" | mean_game={sr_mean:.4f} maze_p={maze_prob[0]:.2f}", flush=True)
            if (sr_mean, -st_mean) > (best[0], -best[1]):
                best = (sr_mean, st_mean)
                save_checkpoint(
                    args.out, model=model, optimizer=opt, save_rng=False,
                    extra={
                        "phase": 1, "arch": arch, "arch_cfg": arch_cfg, "obs_shape": obs_shape,
                        "env_cfg": cfg.__dict__, "trainer": "dagger_v2",
                        "dist_channel": bool(args.dist_channel),
                        "best_val_fixed_sr": sr_mean, "val_strict_sr": float(np.mean([r["sr"] for r in rs_strict])),
                        "final_stop_sr_ppo": sr_mean,  # usado por el juego para el dist_cap
                        "val_sets": list(args.val_sets), "maze_frac": list(args.maze_frac),
                        "round": rnd, "updates": total_updates,
                    },
                )
                print(f"   ✅ BEST -> {args.out}", flush=True)

    logger.close()
    print(f"Done. rounds={rnd} updates={total_updates} best_val={best}")


if __name__ == "__main__":
    main()
