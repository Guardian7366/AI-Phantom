"""Pruebas del entrenador v2 y de la pantalla TRAINING (sin ventana: SDL dummy).

Sesiones diminutas: solo comprueban que todo está conectado (red v2, currículo,
validación, guardado protegido y la demostración con sprites HD), no que aprenda.
"""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pytest
import torch

from ai_phantom.agents.ppo.factory import arch_from_extra
from ai_phantom.envs.maze.curriculum import DEFAULT_MAZE_CURRICULUM
from ai_phantom.training import DaggerConfig, DaggerTrainer, StageSampler

TINY = dict(
    n_envs=8, steps_per_round=4, updates_per_round=3, batch=32, replay=2000, width=8,
    train_iters=(4, 6), test_iters=8, eval_every=50, eval_strict=False, val_sets=("val_v1",),
    val_cases=10, log_runs=False, verbose=False, curriculum=True,
)


def test_stage_sampler_progress_and_review():
    sp = StageSampler(DEFAULT_MAZE_CURRICULUM, start=2)
    n = len(DEFAULT_MAZE_CURRICULUM)
    assert sp.current_index(0.0) == 2 and sp.current_index(1.0) == n - 1
    assert [sp.current_index(p) for p in (0.0, 0.3, 0.6, 0.99)] == sorted(sp.current_index(p) for p in (0.0, 0.3, 0.6, 0.99))
    picks = {sp.pick(1.0) for _ in range(400)}
    assert n - 1 in picks and min(picks) < n - 1   # repasa etapas anteriores
    assert StageSampler(DEFAULT_MAZE_CURRICULUM, start=0).pick(0.0) == 0


def test_trainer_from_scratch_saves_v2_checkpoint(tmp_path):
    out = str(tmp_path / "ghost.pt")
    tr = DaggerTrainer(DaggerConfig(out=out, minutes=0.05, **TINY))
    st = tr.run()
    assert st.phase == "done" and st.error is None
    assert st.round >= 1 and st.updates >= 3
    assert st.val and st.saved and os.path.exists(out)
    assert st.stage_index >= 0 and st.stage_name == DEFAULT_MAZE_CURRICULUM[st.stage_index].name
    payload = torch.load(out, map_location="cpu", weights_only=False)
    arch, _ = arch_from_extra(payload["extra"])
    assert arch == "recurrent_conv_v1" and payload["extra"]["dist_channel"] is False
    assert tuple(payload["extra"]["obs_shape"])[0] == 5          # sin canal BFS
    assert payload["extra"]["curriculum"] is True
    model, ver = tr.model_snapshot()
    assert model is not None and ver >= 1 and not model.training


def _fake_eval(scores):
    """_eval_vals falso: devuelve (SR, stretch) de la lista, uno por llamada (el último se repite)."""
    calls = {"i": 0}

    def fake(self, model, val_sets, env_cfg):
        sr, stretch = scores[min(calls["i"], len(scores) - 1)]
        calls["i"] += 1
        return {"val_v1": sr}, sr, stretch, {"games": [], "stricts": [], "strict_mean": None}
    return fake


def test_guard_never_overwrites_a_better_checkpoint(tmp_path, monkeypatch):
    out = str(tmp_path / "ghost.pt")
    DaggerTrainer(DaggerConfig(out=out, minutes=0.05, **TINY)).run()
    with open(out, "rb") as f:
        original = f.read()

    cfg = DaggerConfig(out=out, init=out, guard=True, minutes=0.03, **TINY)
    # línea base 0.99; el entrenamiento valida peor (0.50) -> no se toca el archivo
    monkeypatch.setattr(DaggerTrainer, "_eval_vals", _fake_eval([(0.99, 1.2), (0.50, 1.5)]))
    st = DaggerTrainer(cfg).run()
    assert st.baseline_mean == 0.99 and not st.saved and st.phase == "done"
    with open(out, "rb") as f:
        assert f.read() == original

    # mismo SR pero recorridos más directos (stretch menor) -> sí mejora y se guarda
    monkeypatch.setattr(DaggerTrainer, "_eval_vals", _fake_eval([(0.99, 1.2), (0.99, 1.1)]))
    st = DaggerTrainer(cfg).run()
    assert st.saved and st.best_mean == 0.99 and st.best_stretch == 1.1
    with open(out, "rb") as f:
        assert f.read() != original


def test_stop_request_ends_quickly_and_pause_freezes_clock(tmp_path):
    import threading
    import time
    tr = DaggerTrainer(DaggerConfig(out=str(tmp_path / "g.pt"), minutes=5.0, **TINY))
    t = threading.Thread(target=tr.run, daemon=True)
    t.start()
    while tr.status_snapshot().round < 1 and t.is_alive():
        time.sleep(0.05)
    tr.set_paused(True)
    a = tr.elapsed_minutes()
    time.sleep(0.4)
    assert tr.elapsed_minutes() == pytest.approx(a, abs=1e-6)   # la pausa no cuenta
    tr.set_paused(False)
    tr.request_stop(final_eval=False)
    t.join(timeout=60)
    assert not t.is_alive()
    assert tr.status_snapshot().finished


def test_training_screen_end_to_end(tmp_path, monkeypatch):
    import pygame
    pygame.init()
    import utils.maze_train as mt
    from utils.conf import Config

    ckpt = str(tmp_path / "v2" / "ghost_v2_nobfs.pt")
    monkeypatch.setattr(mt, "V2_CKPT", ckpt)
    monkeypatch.setattr(mt, "V2_BACKUP_DIR", str(tmp_path / "v2" / "backup"))
    monkeypatch.setattr(mt.MazeTrainingScreen, "trainer_overrides", dict(minutes=0.05, **TINY))

    screen = mt.MazeTrainingScreen(Config(), show_start_popup=False)
    assert screen.started
    while screen.trainer is None:   # espera si un hilo de una prueba anterior aún termina
        screen._try_launch()
        pygame.time.wait(20)
    assert screen.trainer.cfg.curriculum and screen.trainer.cfg.init is None

    # Unos cuadros a mano: dibuja la demostración, las estadísticas y los botones
    deadline = pygame.time.get_ticks() + 90_000
    while not screen.ended and pygame.time.get_ticks() < deadline:
        screen._recalc_layout()
        screen._poll_status()
        screen.showcase.update(pygame.time.get_ticks(), 30)
        screen.screen.fill((10, 12, 18))
        screen._draw_title(); screen._draw_banner(); screen._draw_maze_area()
        screen._draw_stats_area(); screen._draw_controls()
        pygame.time.wait(10)
    assert screen.ended and screen.status.phase == "done" and screen.status.error is None
    assert screen.showcase.episodes >= 1
    screen._draw_popup_end()
    assert os.path.exists(ckpt)

    # RESTART respalda el checkpoint y la sesión siguiente arranca de cero
    dst = mt.restart_training()
    assert dst and os.path.exists(dst) and not os.path.exists(ckpt)
    # CONTINUE (checkpoint presente) usa el guard
    mt.shutil.copy(dst, ckpt)
    cfg = mt.build_trainer_config()
    assert cfg.init == ckpt and cfg.guard and cfg.curriculum and cfg.val_sets == ("val_v1", "val_maze_v1")


def test_training_screen_reports_errors(tmp_path, monkeypatch):
    import pygame
    pygame.init()
    import utils.maze_train as mt
    from utils.conf import Config

    bad = tmp_path / "bad.pt"
    torch.save({"model_state": {}, "extra": {"arch": "cnn_flatten_v0"}}, bad)   # v1: no sirve para continuar
    monkeypatch.setattr(mt, "V2_CKPT", str(bad))
    monkeypatch.setattr(mt.MazeTrainingScreen, "trainer_overrides", dict(minutes=0.05, **TINY))
    screen = mt.MazeTrainingScreen(Config(), show_start_popup=False)
    deadline = pygame.time.get_ticks() + 30_000
    while not screen.ended and pygame.time.get_ticks() < deadline:
        screen._try_launch()
        screen._poll_status()
        pygame.time.wait(20)
    assert screen.ended and screen.status.phase == "error" and "v2" in (screen.status.error or "")
    screen._draw_popup_end()
    assert bad.exists()   # no se tocó


def test_new_session_waits_for_previous_worker_and_sees_its_checkpoint(tmp_path, monkeypatch):
    """Si la sesión anterior sigue validando, la nueva arma su config después y continúa desde su checkpoint."""
    import threading
    import pygame
    pygame.init()
    import utils.maze_train as mt
    from utils.conf import Config

    ckpt = str(tmp_path / "ghost.pt")
    monkeypatch.setattr(mt, "V2_CKPT", ckpt)
    monkeypatch.setattr(mt.MazeTrainingScreen, "trainer_overrides", dict(minutes=0.02, **TINY))
    release = threading.Event()

    def prev_worker():          # sesión anterior: guarda su checkpoint al terminar de validar
        release.wait(10)
        DaggerTrainer(DaggerConfig(out=ckpt, minutes=0.02, **TINY)).run()

    prev = threading.Thread(target=prev_worker, daemon=True)
    prev.start()
    monkeypatch.setattr(mt, "_PREV_THREAD", prev)

    screen = mt.MazeTrainingScreen(Config(), show_start_popup=False)
    assert screen.started and screen.trainer is None and screen._launch_pending
    assert "WAITING" in screen._banner_message()
    assert not os.path.exists(ckpt)
    release.set()
    prev.join(timeout=60)
    screen._try_launch()
    assert screen.trainer is not None and not screen._launch_pending
    assert screen.trainer.cfg.init == ckpt and screen.trainer.cfg.guard   # continúa, no desde cero
    screen._stop_trainer(final_eval=False)
    screen.thread.join(timeout=60)


def test_cli_exits_nonzero_when_training_fails(tmp_path, monkeypatch):
    import sys
    from scripts import train_v2
    monkeypatch.setattr(sys, "argv", ["train_v2", "--out", str(tmp_path / "o.pt"), "--init", str(tmp_path / "falta.pt"),
                                      "--minutes", "0.01"])
    with pytest.raises(SystemExit) as e:
        train_v2.main()
    assert "fallido" in str(e.value)


def test_game_samples_the_same_mazes_as_the_training_curriculum_end():
    from collections import Counter
    from ai_phantom.envs.maze.curriculum import sample_game_stage
    names = Counter(sample_game_stage().name for _ in range(1000))
    last = DEFAULT_MAZE_CURRICULUM[-1].name
    assert names[last] > 600                                 # domina la etapa final
    assert len(names) == len(DEFAULT_MAZE_CURRICULUM)        # y repasa todas las anteriores
    sp = StageSampler(DEFAULT_MAZE_CURRICULUM, start=0)      # el mismo muestreo que el final del entrenamiento
    assert sp.current_index(1.0) == len(DEFAULT_MAZE_CURRICULUM) - 1


def test_game_uses_curriculum_mazes_with_v2_checkpoint():
    from utils.conf import V2_CKPT
    if not os.path.exists(V2_CKPT) or os.path.getsize(V2_CKPT) < 10_000:
        pytest.skip("checkpoint v2 no disponible (git lfs pull)")
    import pygame
    pygame.init()
    from utils.conf import Config
    from utils.maze_game import MazeGameScreen
    g = MazeGameScreen(Config())
    seen = set()
    for _ in range(40):
        g._new_episode()
        seen.add(g.maze_stage_name)
        stage = next(s for s in DEFAULT_MAZE_CURRICULUM if s.name == g.maze_stage_name)
        assert g.maze_env.cfg.maze_generator == stage.generator
    assert any(n.startswith("maze_") for n in seen)
