# scripts/train_v2.py
"""
Entrenamiento del fantasma v2 (puntos 2 y 3) por línea de comandos.

  Red convolucional recurrente (RecurrentConvActorCritic) entrenada con DAgger:
  la red maneja (con algo de exploración) y el BFS etiqueta la acción óptima
  en CADA estado visitado, incluidos los estados después de un error. Así
  aprende a recuperarse (la BC vieja solo veía el camino perfecto).

  - Etiquetas suaves: si hay varias acciones óptimas, todas reciben peso.
  - Aumentación con las 8 simetrías de la grilla (giros/reflejos + reasignar acciones).
  - Valor auxiliar: 0.99^distancia (sirve como arranque para PPO).
  - Mejor checkpoint elegido por val_v1 (modo juego); holdout nunca se usa aquí.

La lógica vive en ai_phantom/training/dagger_v2.py (la comparte la pantalla de
entrenamiento del juego). Este script solo traduce los argumentos.

Variantes:
  --dist-channel     (B) la red ve el canal de distancia BFS
  (por defecto)      (C) SIN canal BFS: tiene que planificar sola
  --curriculum       el tipo de laberinto sube de complejidad con el tiempo (curriculum.py)
  --guard            mide --init antes y solo sobrescribe --out si lo supera

Uso:
  python -m scripts.train_v2 --out results/checkpoints/v2/ghost_v2_nobfs.pt --minutes 60
"""
from __future__ import annotations

import argparse

from ai_phantom.training import DaggerConfig, DaggerTrainer
# Reexportados por compatibilidad con código que importaba estos nombres de aquí.
from ai_phantom.training.dagger_v2 import (  # noqa: F401
    ACTIONS, SYMS, TRAIN_SEED_BASE, Replay, augment, make_env_cfg, random_valid_action, teacher_soft_label,
)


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
    ap.add_argument("--curriculum", action="store_true",
                    help="currículo por complejidad (ruido -> laberintos con ciclos -> callejones); ignora --maze-frac")
    ap.add_argument("--curriculum-start", type=int, default=0, help="etapa inicial del currículo (0 = ruido ligero)")
    ap.add_argument("--val-sets", nargs="+", default=["val_v1"], help="sets de validación; BEST usa el promedio")
    ap.add_argument("--guard", action="store_true", help="con --init: solo guarda si supera al checkpoint inicial")
    a = ap.parse_args()

    cfg = DaggerConfig(
        out=a.out, init=a.init, minutes=a.minutes, dist_channel=a.dist_channel, width=a.width,
        train_iters=tuple(a.train_iters), test_iters=a.test_iters, n_envs=a.n_envs,
        steps_per_round=a.steps_per_round, updates_per_round=a.updates_per_round, batch=a.batch, lr=a.lr,
        beta_rounds=a.beta_rounds, beta_start=a.beta_start, eps=a.eps, eval_every=a.eval_every,
        replay=a.replay, seed=a.seed, maze_frac=tuple(a.maze_frac), curriculum=a.curriculum,
        curriculum_start=a.curriculum_start, val_sets=tuple(a.val_sets), guard=a.guard,
    )
    status = DaggerTrainer(cfg).run()
    if status.phase == "error":
        # run() captura la excepción para la interfaz; aquí hay que fallar con código distinto de cero
        raise SystemExit(f"Entrenamiento fallido: {status.error}")


if __name__ == "__main__":
    main()
