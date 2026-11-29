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
