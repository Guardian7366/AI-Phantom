# AI Phantom

Proyecto RL sin gymnasium para resolver laberintos 2D.

## Quick start

1. Runs a quick test of the maze environment and BFS planner to ensure everything works.

```
python -m scripts.smoke_test
```

2. Trains a PPO agent in the maze environment (phase 0, no walls).

```
python -m scripts.train_ppo
```

3. Pretrains a behavioral cloning (BC) agent for phase 1 (with walls), using teacher trajectories.

```
python -m scripts.pretrain_bc_phase1
```

4. Trains a PPO agent in the maze environment (phase 1, with walls), possibly using BC warm-start.

```
python -m scripts.train_phase1
```

## Evaluación fiable (conjuntos congelados)

La métrica "9.5" antes salía de 140 laberintos repetidos en cada evaluación (margen ±3.6 pts) y con
terminación por loops. Ahora:

| Conjunto | Casos | Uso |
|---|---|---|
| `val_v1` | 600 | gate de etapas, promoción y elección de BEST |
| `test_v1` | 2000 | solo confirma el criterio de parada |
| `holdout_v1` | 2000 | solo reporte final (`scripts/eval_fixed.py`); el entrenamiento no lo carga |

Los casos (paredes, inicio, meta) viven en `results/eval_sets/*.npz`. Dos modos de evaluación:
`game` (como el juego: sin terminar por loops, 256 pasos) y `strict` (el criterio viejo de entrenamiento).

```
python -m scripts.eval_fixed --ckpt results/checkpoints/final_phase1.pt
```

Parada automática de `train_phase1`: VAL ≥ 0.985 → se corre `test_v1`; se detiene si SR ≥ 0.99 **y** el
límite inferior de Wilson 95% ≥ 0.98. Cada corrida guarda sus métricas en `results/runs/phase1_<fecha>/`
(`val_fixed`, `test_stop`, con causas de fallo). `AI_PHANTOM_TOTAL_UPDATES` y `AI_PHANTOM_RUN_NAME` permiten
ajustar la corrida.

## Fantasma v2: red convolucional recurrente sin canal BFS (puntos 2 y 3)

- `ai_phantom/agents/ppo/recurrent_model.py`: red totalmente convolucional (~30 mil parámetros, antes 1.2 M).
  Un bloque 3×3 con compuerta se repite K veces con los mismos pesos (entrena con K∈[20,32], juega con K=40
  y más vueltas en grillas grandes). Funciona en cualquier tamaño de grilla.
- **No recibe el canal de distancia BFS**: planifica sola. El entorno sigue calculando la distancia solo para
  etiquetar/recompensar durante el entrenamiento.
- `scripts/train_v2.py`: DAgger (la red maneja y el BFS etiqueta cada estado, incluso después de un error),
  etiquetas suaves, 8 simetrías de la grilla y valor auxiliar. `--dist-channel` entrena la variante con canal BFS.
- `ai_phantom/agents/ppo/factory.py`: los checkpoints guardan `arch`/`arch_cfg`; el juego y `eval_fixed`
  construyen la red correcta. El juego usa `results/checkpoints/v2/ghost_v2_nobfs.pt` si existe.

```
python -m scripts.train_v2 --out results/checkpoints/v2/ghost_v2_nobfs.pt --minutes 30
python -m scripts.eval_fixed --ckpt results/checkpoints/v2/ghost_v2_nobfs.pt
```

`holdout_24` (500 laberintos 24×24) mide generalización a grillas más grandes; la red v1 no puede correrlo.

### v2 entrenado con laberintos procedurales

`scripts/train_v2.py --maze-frac 0.4 0.6 --val-sets val_v1 val_maze_v1 --init <ckpt>` mezcla laberintos del punto 4
(backtracker/prim/wilson, ciclos y salitas) con el ruido original, y elige el BEST por el promedio en ambos sets.
`results/checkpoints/v2/ghost_v2_nobfs.pt` (el que carga el juego) es esta versión; la anterior, entrenada solo con
ruido, queda en `ghost_v2_nobfs_noise.pt`.
