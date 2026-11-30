# AI Phantom

Juego de laberinto 2D en pygame con un fantasma entrenado por aprendizaje por refuerzo (PPO + BC/DAgger)
que recorre el laberinto para atrapar al jugador. Sin gymnasium.

## Requisitos

- Python 3.10 o superior (probado con 3.11), `numpy>=2`, `pygame-ce`, `torch>=2.7`.
- [Git LFS](https://git-lfs.com): los checkpoints (`results/checkpoints/**/*.pt`) se guardan con LFS.

```
git lfs install
git clone https://github.com/Guardian7366/AI-Phantom
cd AI-Phantom
python -m venv venv311 && source venv311/bin/activate   # en Windows: venv311\Scripts\activate
pip install -r requirements.txt        # para correr tests: requirements-dev.txt
python -m scripts.check_cuda           # opcional: muestra si torch ve la GPU
```

Si ya clonaste sin LFS, ejecuta `git lfs pull`. Todos los comandos se lanzan desde la raíz del repo.

## Jugar

```
python main.py
```

En el menú elige **Maze** para entrenar desde la interfaz (ver «Pantalla TRAINING») o **Maze Game** para jugar contra el fantasma.
El juego elige el checkpoint (ver `utils/checkpoints.py`): el mejor v2 disponible por su validación guardada
(`results/checkpoints/v2/ghost_v2_nobfs.pt` o un respaldo de RESTART en `results/checkpoints/v2/backup/`; a igualdad gana el principal) y,
solo si no hay ningún v2 legible, `final_phase1.pt`, `best_phase1.pt` y `best_phase0.pt` (v1, laberintos de ruido). Sin ningún checkpoint, **Maze Game** aparece bloqueado.
Los checkpoints guardan su arquitectura, así que el juego construye la red correcta.

## Pantalla TRAINING (menú → Maze)

Entrena el **fantasma v2** (red recurrente sin canal BFS, DAgger) en vivo, con el mismo código que
`scripts/train_v2.py` (`ai_phantom/training/dagger_v2.py`, en un hilo aparte):

- **Demostración**: el fantasma, con el modelo más reciente, persigue a la persona en laberintos del tipo
  que el currículo está usando ahora, con los sprites HD y el autotiling del juego.
- **Currículo de laberintos** (`ai_phantom/envs/maze/curriculum.py`): ruido → laberintos abiertos con ciclos y salas
  → laberintos casi perfectos con callejones. Siempre se repasan etapas anteriores.
- **Estadísticas**: tiempo activo, ronda, etapa, pérdida, acierto frente al maestro BFS, validación en
  `val_v1` y `val_maze_v1` (conjuntos congelados) y estado del checkpoint.
- **CONTINUE** parte de `results/checkpoints/v2/ghost_v2_nobfs.pt` y **solo lo sobrescribe si valida mejor**
  (primero mide el actual como línea base). **RESTART** lo copia a `results/checkpoints/v2/backup/` (no se versiona)
  y entrena desde cero. Sin checkpoint v2, la primera sesión arranca desde cero.
- **PAUSE / xN / FINISH**: pausa (no cuenta como tiempo de entrenamiento), velocidad de la demostración y
  terminar la sesión validando antes de guardar. La validación no cuenta contra el tiempo de la sesión.
- Una sesión dura 10 minutos de entrenamiento activo (`AI_PHANTOM_TRAIN_MINUTES` la ajusta). Repetirla sigue mejorando.

**Entrenar y jugar usan los mismos laberintos.** `StageSampler` (`ai_phantom/envs/maze/curriculum.py`) es la fuente única:
el entrenamiento lo recorre de la etapa inicial a la final, y el juego (con el checkpoint v2) usa `sample_game_stage()`,
es decir, la distribución de la etapa final (≈70 % `maze_hard`, el resto repasa etapas anteriores). El juego lo muestra
en `MAZE:` del panel INFO. Los checkpoints v1 siguen jugando en ruido.

La percepción parcial y la energía del jugador no se entrenan: son el cerebro con reglas de `ai_phantom/behavior`,
que decide **a dónde** ir. Esta red aprende **cómo** llegar, por eso el entrenamiento usa la posición real de la meta.
El pipeline v1 (PPO/BC por fases) sigue disponible por línea de comandos (abajo) pero ya no se usa desde la interfaz.

## Entrenar

Fantasma v2 (recomendado, ver más abajo):

```
python -m scripts.train_v2 --out results/checkpoints/v2/ghost_v2_nobfs.pt --minutes 30
python -m scripts.train_v2 --out results/checkpoints/v2/ghost_v2_nobfs.pt --init results/checkpoints/v2/ghost_v2_nobfs.pt \
    --guard --curriculum --curriculum-start 2 --beta-start 0.25 --lr 7e-4 --val-sets val_v1 val_maze_v1   # lo que hace CONTINUE
```

Pipeline original (red v1, por fases):

```
python -m scripts.smoke_test            # prueba rápida de entorno y planificador BFS
python -m scripts.train_ppo             # fase 0: sin paredes
python -m scripts.pretrain_bc_phase1    # BC con trayectorias del maestro BFS
python -m scripts.train_phase1          # fase 1: con paredes, arranque opcional desde BC
```

Consejo de entrenamiento v1: el entrenamiento es acumulativo; correrlo 2 veces seguidas sube el rendimiento
(≈ 8.5–9.0), pero no una tercera vez. No hay garantía de llegar a 1.0.

Cada corrida guarda sus métricas en `results/runs/<nombre>_<fecha>/` (`metrics.csv` y `metrics.jsonl`).
Esa carpeta **no se versiona** (está en `.gitignore`). `AI_PHANTOM_TOTAL_UPDATES` y `AI_PHANTOM_RUN_NAME`
ajustan la corrida de `train_phase1`.

## Evaluar

```
python -m scripts.eval_fixed --ckpt results/checkpoints/v2/ghost_v2_nobfs.pt
python -m scripts.eval_chase --set results/eval_sets/val_v1.npz --n 200   # persecución; no necesita torch
python -m pytest tests -q                                                  # tests (requiere requirements-dev.txt)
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

Los reportes se escriben en `results/eval_reports/` (se versionan). Parada automática de `train_phase1`: VAL ≥ 0.985 → se corre `test_v1`; se detiene si SR ≥ 0.99 **y** el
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

## Percepción parcial y jugador móvil (puntos 5 y 6)

`ai_phantom/behavior/` contiene el cerebro del fantasma (`ghost_brain.py`: patrulla, investiga, alerta,
persigue y busca con visión por línea de vista), la percepción (`perception.py`) y el jugador móvil con energía
(`player_controller.py`). El cerebro entrega una celda *creída* donde hoy va la meta real, de modo que la
política RL navega sin cambios. `scripts/eval_chase.py` mide este comportamiento; su integración en el juego
se publica en un PR aparte.

## Estructura

| Carpeta | Contenido |
|---|---|
| `ai_phantom/agents/ppo` | redes (v1 y v2 recurrente), PPO, políticas |
| `ai_phantom/envs/maze` | entorno, generadores procedurales y currículo |
| `ai_phantom/eval` | evaluación por lotes, conjuntos congelados, estadística (Wilson) |
| `ai_phantom/behavior` | percepción y cerebro del fantasma, jugador |
| `scripts/` | entrenamiento, evaluación y utilidades |
| `utils/`, `main.py` | interfaz pygame (menús, juego, entrenamiento) |
| `assets/` | sprites, fuentes, sonidos |
| `results/` | `checkpoints/` (LFS), `eval_sets/`, `eval_reports/` (versionados); `runs/` (no versionado) |

### v2 entrenado con laberintos procedurales

`scripts/train_v2.py --maze-frac 0.4 0.6 --val-sets val_v1 val_maze_v1 --init <ckpt>` mezcla laberintos del punto 4
(backtracker/prim/wilson, ciclos y salitas) con el ruido original, y elige el BEST por el promedio en ambos sets.
`results/checkpoints/v2/ghost_v2_nobfs.pt` (el que carga el juego) es esta versión; la anterior, entrenada solo con
ruido, queda en `ghost_v2_nobfs_noise.pt`.
