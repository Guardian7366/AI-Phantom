"""El juego elige el mejor checkpoint v2 (principal o respaldo de RESTART) antes de caer al v1."""
import os
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest
import torch

from utils import checkpoints, conf


def _ck(path, sr, arch="recurrent_conv_v1"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    extra = {"arch": arch}
    if sr is not None:
        extra["best_val_fixed_sr"] = sr
    torch.save({"model_state": {}, "extra": extra}, path)


@pytest.fixture
def layout(tmp_path, monkeypatch):
    d = tmp_path / "ck"
    monkeypatch.setattr(conf, "V2_CKPT", str(d / "v2" / "ghost_v2_nobfs.pt"))
    monkeypatch.setattr(conf, "V2_BACKUP_DIR", str(d / "v2" / "backup"))
    monkeypatch.setattr(conf, "FINAL_1", str(d / "final_phase1.pt"))
    monkeypatch.setattr(conf, "PHASE_1", str(d / "best_phase1.pt"))
    monkeypatch.setattr(conf, "PHASE_0", str(d / "best_phase0.pt"))
    return d


def test_main_v2_wins_over_older_backup(layout):
    _ck(conf.V2_CKPT, 1.0)
    _ck(os.path.join(conf.V2_BACKUP_DIR, "b.pt"), 0.9)
    _ck(conf.FINAL_1, None, arch="cnn_flatten_v0")
    assert checkpoints.pick_game_checkpoint() == conf.V2_CKPT


def test_after_restart_game_uses_backup_not_v1(layout):
    """El caso reportado: RESTART mueve el v2 al respaldo; el juego NO debe bajar al v1."""
    _ck(conf.FINAL_1, None, arch="cnn_flatten_v0")
    backup = os.path.join(conf.V2_BACKUP_DIR, "ghost_v2_nobfs_20261130_000000.pt")
    _ck(backup, 1.0)
    assert not os.path.exists(conf.V2_CKPT)
    assert checkpoints.pick_game_checkpoint() == backup


def test_weak_restart_checkpoint_does_not_replace_better_backup(layout):
    _ck(conf.V2_CKPT, 0.05)                       # primera validación de un entrenamiento desde cero
    backup = os.path.join(conf.V2_BACKUP_DIR, "b.pt")
    _ck(backup, 1.0)
    assert checkpoints.pick_game_checkpoint() == backup
    _ck(conf.V2_CKPT, 1.0)                        # ya lo alcanzó: el principal gana el empate
    assert checkpoints.pick_game_checkpoint() == conf.V2_CKPT


def test_newest_backup_among_equals_and_unreadable_files_are_skipped(layout):
    os.makedirs(conf.V2_BACKUP_DIR, exist_ok=True)
    with open(conf.V2_CKPT, "w") as f:            # puntero de Git LFS sin descargar
        f.write("version https://git-lfs.github.com/spec/v1\noid sha256:00\nsize 1\n")
    old = os.path.join(conf.V2_BACKUP_DIR, "old.pt")
    new = os.path.join(conf.V2_BACKUP_DIR, "new.pt")
    _ck(old, 1.0)
    time.sleep(0.05)
    _ck(new, 1.0)
    assert checkpoints.pick_game_checkpoint() == new


def test_falls_back_to_v1_only_without_any_v2(layout):
    assert checkpoints.pick_game_checkpoint() is None
    _ck(conf.FINAL_1, None, arch="cnn_flatten_v0")
    assert checkpoints.pick_game_checkpoint() == conf.FINAL_1


def test_restart_training_then_pick(layout, monkeypatch):
    import utils.maze_train as mt
    monkeypatch.setattr(mt, "V2_CKPT", conf.V2_CKPT)
    monkeypatch.setattr(mt, "V2_BACKUP_DIR", conf.V2_BACKUP_DIR)
    _ck(conf.V2_CKPT, 1.0)
    _ck(conf.FINAL_1, None, arch="cnn_flatten_v0")
    dst = mt.restart_training()
    assert dst and not os.path.exists(conf.V2_CKPT)
    assert checkpoints.pick_game_checkpoint() == dst
